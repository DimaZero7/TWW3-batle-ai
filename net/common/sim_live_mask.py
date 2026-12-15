"""B1 Dead-Column Mask & Sim-to-Real Gate (Step 2 infrastructure).

Prevents sim-to-real feature drift between simulator rollouts and live WH3 game logs:
  1. `compute_mask(sim_rows, live_by_battle, binary_cols=...)`:
       Mutes column c (replaces with train mean mu[c]) when:
         - std_sim(c) < 1e-6 OR std_live(c) < 1e-6 (constant/dead in either domain), OR
         - Continuous col: out-of-range rate outside sim [q0.5, q99.5] exceeds 5% PERSISTENTLY
           across live battles (median across battles > 5% OR >= 30% of battles exceed 5%,
           preventing a single anomalous battle from muting a healthy feature), OR
         - Binary col: |event_rate_live_b - event_rate_sim| exceeds binary_diff_thresh
           persistently across live battles.
  2. `FeatureMask`: nn.Module holding `(mask, mu)` as registered buffers so train, exam,
     and live bridge apply the exact same frozen mask from the checkpoint.
  3. `sim_live_gate(model_fn, sim_rows, live_rows, mask, mu)`:
       <=10s pre-acceptance check rejecting weights if:
         (a) any alive column has flip_live(c) > 0.05 AND KS(sim, live) > 0.30, OR
         (b) single-class collapse: any class share > 0.80 live vs < 0.50 sim, OR
         (c) logit blowup: max|logit_live| > 3.0 * max|logit_sim|.
  4. `load_live_companion_docs`: parses real `build/nn-arena/runs/*/companion.jsonl` logs.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


def _to_numpy_2d(x: Any) -> np.ndarray:
    if torch is not None and isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def ks_2sample(a: np.ndarray, b: np.ndarray) -> float:
    """Exact 2-sample Kolmogorov-Smirnov statistic sup_x |F_a(x) - F_b(x)| in pure NumPy."""
    a = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return 0.0
    both = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, both, side="right") / float(na)
    cdf_b = np.searchsorted(b, both, side="right") / float(nb)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _detect_binary_cols(sim: np.ndarray, live: np.ndarray, eps: float = 1e-5) -> set:
    D = sim.shape[1]
    out = set()
    for c in range(D):
        sc = sim[:, c]
        lc = live[:, c]
        s_bin = np.all((np.abs(sc) <= eps) | (np.abs(sc - 1.0) <= eps))
        l_bin = np.all((np.abs(lc) <= eps) | (np.abs(lc - 1.0) <= eps))
        if s_bin and l_bin:
            out.add(c)
    return out


def compute_mask(
    sim_rows: Any,
    live_by_battle: Union[Mapping[str, Any], Sequence[Any]],
    binary_cols: Optional[Iterable[int]] = None,
    *,
    auto_binary: bool = True,
    std_eps: float = 1e-6,
    oor_thresh: float = 0.05,
    persist_battle_frac: float = 0.30,
    binary_diff_thresh: float = 0.25,
    col_names: Optional[Sequence[str]] = None,
    exempt_single_matchup_cols: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """Compute B1 dead/drifted column mask with per-battle persistence (Astra #4).

    Returns dict with:
      - mask: np.ndarray[D] bool (True = alive, False = muted)
      - mu: np.ndarray[D] float32 (train mean used for muting)
      - reasons: list[str] length D ("alive", "dead_sim", "dead_live", "oor_persistent", "binary_drift")
      - flagged_single_battle: list[int] (cols exceeding 5% in >=1 battle but NOT persistent -> review only)
      - per_col: list[dict] compact diagnostics per column
      - n_alive, n_muted, n_battles, n_sim, n_live
    """
    sim = _to_numpy_2d(sim_rows)
    N_sim, D = sim.shape

    battles: List[Tuple[str, np.ndarray]] = []
    if isinstance(live_by_battle, Mapping):
        for bid, arr in live_by_battle.items():
            a = _to_numpy_2d(arr)
            if a.shape[0] > 0:
                if a.shape[1] != D:
                    raise ValueError(f"Battle {bid} has D={a.shape[1]}, expected {D}")
                battles.append((str(bid), a))
    else:
        for idx, arr in enumerate(live_by_battle):
            a = _to_numpy_2d(arr)
            if a.shape[0] > 0:
                if a.shape[1] != D:
                    raise ValueError(f"Battle #{idx} has D={a.shape[1]}, expected {D}")
                battles.append((f"b{idx}", a))

    if not battles:
        raise ValueError("live_by_battle contains no live rows")

    live_all = np.concatenate([a for _, a in battles], axis=0)
    mu = sim.mean(axis=0).astype(np.float32)
    std_sim = sim.std(axis=0)
    std_live = live_all.std(axis=0)

    q_lo = np.quantile(sim, 0.005, axis=0)
    q_hi = np.quantile(sim, 0.995, axis=0)

    bin_set = set(int(c) for c in (binary_cols or ()))
    if auto_binary:
        bin_set |= _detect_binary_cols(sim, live_all)
    exempt_set = set(int(c) for c in (exempt_single_matchup_cols or ()))
    small_live_set = len(battles) <= 4
    eff_persist_frac = max(float(persist_battle_frac), 0.50) if small_live_set else float(persist_battle_frac)

    mask = np.ones(D, dtype=bool)
    reasons: List[str] = ["alive"] * D
    flagged_single: List[int] = []
    per_col: List[Dict[str, Any]] = []

    for c in range(D):
        is_bin = c in bin_set
        is_exempt_col = c in exempt_set
        name = col_names[c] if (col_names is not None and c < len(col_names)) else f"c{c}"
        s_sim = float(std_sim[c])
        s_live = float(std_live[c])
        ks_val = ks_2sample(sim[:, c], live_all[:, c])
        live_battle_std = float(np.std([float(a[:, c].mean()) for _, a in battles])) if len(battles) > 1 else 0.0

        if is_bin:
            sim_rate = float(sim[:, c].mean())
            b_diffs = [abs(float(a[:, c].mean()) - sim_rate) for _, a in battles]
            med_metric = float(np.median(b_diffs))
            frac_over = float(np.mean([d > binary_diff_thresh for d in b_diffs]))
            max_metric = float(np.max(b_diffs))
            pooled_oor = abs(float(live_all[:, c].mean()) - sim_rate)
            # Require pooled domain shift > thresh as well, so battle-level indicators (constant 0 or 1 within
            # each battle, e.g. has_battery/has_crest) with matching sim/live mix are NOT falsely muted!
            if small_live_set:
                persistent = (pooled_oor > binary_diff_thresh) and (med_metric > binary_diff_thresh) and (frac_over >= eff_persist_frac)
            else:
                persistent = (pooled_oor > binary_diff_thresh) and (
                    (med_metric > binary_diff_thresh) or (frac_over >= eff_persist_frac)
                )
        else:
            lo_c, hi_c = float(q_lo[c]), float(q_hi[c])
            b_oors = [float(np.mean((a[:, c] < lo_c) | (a[:, c] > hi_c))) for _, a in battles]
            med_metric = float(np.median(b_oors))
            frac_over = float(np.mean([r > oor_thresh for r in b_oors]))
            max_metric = float(np.max(b_oors))
            pooled_oor = float(np.mean((live_all[:, c] < lo_c) | (live_all[:, c] > hi_c)))
            if small_live_set:
                # Small live set (<=4 battles): require BOTH median > 0.05 AND >= 50% of battles (>=2/3)
                # so healthy columns with median=0.00..0.02 are NEVER muted by a single battle!
                persistent = (med_metric > oor_thresh) and (frac_over >= eff_persist_frac)
            else:
                persistent = (med_metric > oor_thresh) or (frac_over >= eff_persist_frac)

        # Keep matchup-exempt columns alive against dead_live/binary_drift whenever ALL live battles share
        # near-zero cross-battle variance (live_battle_std < 0.05, e.g. single-matchup showcase sets with 3 or 5+
        # battles where outranged=1.0, has_battery=1.0 across all runs!). Still muted if dead_sim!
        live_const_roster = is_exempt_col and (
            (live_battle_std < 0.05 and (
                s_live < std_eps
                or all(float(a[:, c].std()) < std_eps for _, a in battles)
                or (is_bin and (float(live_all[:, c].mean()) >= 0.90 or float(live_all[:, c].mean()) <= 0.10))
            ))
            or (small_live_set and (
                s_live < std_eps
                or all(float(a[:, c].std()) < std_eps for _, a in battles)
                or (is_bin and (float(live_all[:, c].mean()) >= 0.90 or float(live_all[:, c].mean()) <= 0.10))
            ))
        )

        reason = "alive"
        if s_sim < std_eps:
            mask[c] = False
            reason = "dead_sim"
        elif s_live < std_eps:
            if not live_const_roster:
                mask[c] = False
                reason = "dead_live"
        elif persistent:
            if not (is_bin and live_const_roster):
                mask[c] = False
                reason = "binary_drift" if is_bin else "oor_persistent"
        elif (not is_bin) and (pooled_oor > oor_thresh or max_metric > oor_thresh):
            flagged_single.append(c)

        reasons[c] = reason
        per_col.append({
            "col": c,
            "name": name,
            "binary": is_bin,
            "alive": bool(mask[c]),
            "reason": reason,
            "mu": round(float(mu[c]), 5),
            "std_sim": round(s_sim, 5),
            "std_live": round(s_live, 5),
            "ks": round(ks_val, 4),
            "pooled_metric": round(pooled_oor, 4),
            "median_battle_metric": round(med_metric, 4),
            "frac_battles_over": round(frac_over, 4),
        })

    return {
        "mask": mask,
        "mu": mu,
        "reasons": reasons,
        "flagged_single_battle": flagged_single,
        "per_col": per_col,
        "n_alive": int(mask.sum()),
        "n_muted": int((~mask).sum()),
        "n_battles": len(battles),
        "n_sim": int(N_sim),
        "n_live": int(live_all.shape[0]),
    }


def apply_mask(x: Any, mask: Any, mu: Any) -> Any:
    """Replace muted columns (~mask) with mu on numpy arrays or torch tensors [..., D]."""
    if torch is not None and isinstance(x, torch.Tensor):
        m = mask.to(device=x.device, dtype=torch.bool) if isinstance(mask, torch.Tensor) else torch.as_tensor(mask, dtype=torch.bool, device=x.device)
        u = mu.to(device=x.device, dtype=x.dtype) if isinstance(mu, torch.Tensor) else torch.as_tensor(mu, dtype=x.dtype, device=x.device)
        return torch.where(m, x, u)
    arr = np.asarray(x, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    u = np.asarray(mu, dtype=np.float32)
    return np.where(m, arr, u)


if nn is not None:
    class FeatureMask(nn.Module):
        """Frozen B1 (mask, mu) stored as registered buffers inside a checkpointed model."""

        def __init__(self, dim: int, mask: Optional[Any] = None, mu: Optional[Any] = None):
            super().__init__()
            m0 = torch.ones(dim, dtype=torch.bool) if mask is None else torch.as_tensor(mask, dtype=torch.bool).clone()
            u0 = torch.zeros(dim, dtype=torch.float32) if mu is None else torch.as_tensor(mu, dtype=torch.float32).clone()
            assert m0.shape == (dim,) and u0.shape == (dim,), (m0.shape, u0.shape, dim)
            self.register_buffer("mask", m0)
            self.register_buffer("mu", u0)

        @torch.no_grad()
        def set_mask(self, mask: Any, mu: Any) -> None:
            self.mask.copy_(torch.as_tensor(mask, dtype=torch.bool, device=self.mask.device))
            self.mu.copy_(torch.as_tensor(mu, dtype=torch.float32, device=self.mu.device))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.where(self.mask, x, self.mu.to(dtype=x.dtype))


def _subsample_2d(arr: np.ndarray, max_n: int) -> np.ndarray:
    if arr.shape[0] <= max_n:
        return arr
    idx = np.linspace(0, arr.shape[0] - 1, max_n, dtype=np.int64)
    return arr[idx]


def _call_logits(model_fn: Callable[[Any], Any], x_np: np.ndarray) -> np.ndarray:
    if torch is not None and isinstance(model_fn, nn.Module):
        dev = next(model_fn.parameters()).device
        with torch.no_grad():
            out = model_fn(torch.as_tensor(x_np, dtype=torch.float32, device=dev))
        return out.detach().cpu().numpy().astype(np.float64)
    out = model_fn(x_np)
    if torch is not None and isinstance(out, torch.Tensor):
        return out.detach().cpu().numpy().astype(np.float64)
    return np.asarray(out, dtype=np.float64)


def sim_live_gate(
    model_fn: Callable[[Any], Any],
    sim_rows: Any,
    live_rows: Any,
    mask: Any,
    mu: Any,
    *,
    max_samples: int = 2000,
    flip_thresh: float = 0.05,
    ks_thresh: float = 0.30,
    collapse_live: float = 0.80,
    collapse_sim: float = 0.50,
    logit_ratio_max: float = 3.0,
    col_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run B1 pre-acceptance sim-to-real gate (<=10s).

    Rejects weights if ANY of:
      1. Any alive col c has flip_live(c) > 0.05 AND KS(sim, live) > 0.30;
      2. Single-class collapse: class share > 0.80 in live AND < 0.50 in sim;
      3. Logit blowup: max|logit_live| > 3.0 * max|logit_sim|.
    """
    t0 = time.perf_counter()
    sim = _subsample_2d(_to_numpy_2d(sim_rows), max_samples)
    live = _subsample_2d(_to_numpy_2d(live_rows), max_samples)
    m = np.asarray(mask, dtype=bool)
    u = np.asarray(mu, dtype=np.float32)

    sim_m = apply_mask(sim.astype(np.float32), m, u)
    live_m = apply_mask(live.astype(np.float32), m, u)

    logits_sim = _call_logits(model_fn, sim_m)
    logits_live = _call_logits(model_fn, live_m)

    # Ignore masked -inf / huge negative sentinel logits when measuring max|logit|
    fin_sim = logits_sim[np.isfinite(logits_sim) & (np.abs(logits_sim) < 1e5)]
    fin_live = logits_live[np.isfinite(logits_live) & (np.abs(logits_live) < 1e5)]
    max_abs_sim = float(np.max(np.abs(fin_sim))) if fin_sim.size else 0.0
    max_abs_live = float(np.max(np.abs(fin_live))) if fin_live.size else 0.0

    pred_sim = np.argmax(logits_sim, axis=-1)
    pred_live = np.argmax(logits_live, axis=-1)
    n_classes = logits_sim.shape[-1]

    shares_sim = [float(np.mean(pred_sim == k)) for k in range(n_classes)]
    shares_live = [float(np.mean(pred_live == k)) for k in range(n_classes)]

    failures: List[str] = []
    # Check 0: per-row logit guard — reject any NaN, any +inf, any abnormally huge positive logit (>= 1e5),
    # and any row without at least one valid finite logit (abs < 1e5), while preserving legal negative masks (-inf / <= -1e5).
    for tag, arr in (("sim", logits_sim), ("live", logits_live)):
        a2 = np.atleast_2d(arr)
        n_nan = int(np.isnan(a2).sum())
        n_posinf = int(np.isposinf(a2).sum())
        n_huge_pos = int((np.isfinite(a2) & (a2 >= 1e5)).sum())
        valid_row = np.isfinite(a2) & (np.abs(a2) < 1e5)
        dead_rows = int(a2.shape[0] == 0 or (~valid_row.any(axis=-1)).sum())
        if n_nan > 0 or n_posinf > 0 or n_huge_pos > 0 or dead_rows > 0:
            failures.append(
                f"nonfinite_logits:{tag}(nan={n_nan},posinf={n_posinf},huge_pos={n_huge_pos},no_finite_rows={dead_rows})"
            )

    # Check 1: per-column flip_live & KS
    offending_cols: List[Dict[str, Any]] = []
    alive_idx = np.nonzero(m)[0]
    for c in alive_idx:
        ks_val = ks_2sample(sim[:, c], live[:, c])
        if ks_val <= ks_thresh:
            continue
        perturbed = live_m.copy()
        perturbed[:, c] = u[c]
        pred_p = np.argmax(_call_logits(model_fn, perturbed), axis=-1)
        flip = float(np.mean(pred_p != pred_live))
        if flip > flip_thresh:
            nm = col_names[c] if (col_names is not None and c < len(col_names)) else f"c{c}"
            offending_cols.append({"col": int(c), "name": nm, "flip_live": round(flip, 4), "ks": round(ks_val, 4)})
    if offending_cols:
        failures.append(f"flip_ks_drift:{len(offending_cols)}_cols")

    # Check 2: single-class collapse
    collapsed_classes = [
        k for k in range(n_classes)
        if shares_live[k] > collapse_live and shares_sim[k] < collapse_sim
    ]
    if collapsed_classes:
        failures.append(f"single_class_collapse:{collapsed_classes}")

    # Check 3: logit blowup
    logit_ratio = max_abs_live / max(max_abs_sim, 1e-6)
    if max_abs_live > logit_ratio_max * max(max_abs_sim, 1e-6):
        failures.append(f"logit_blowup:{max_abs_live:.2f}_vs_{max_abs_sim:.2f}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "offending_cols": offending_cols,
        "collapsed_classes": collapsed_classes,
        "class_shares_sim": [round(s, 4) for s in shares_sim],
        "class_shares_live": [round(s, 4) for s in shares_live],
        "max_abs_logit_sim": round(max_abs_sim, 4),
        "max_abs_logit_live": round(max_abs_live, 4),
        "logit_ratio": round(logit_ratio, 4),
        "n_sim": int(sim.shape[0]),
        "n_live": int(live.shape[0]),
        "n_alive_cols": int(alive_idx.size),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def load_live_companion_docs(
    runs_dirs: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    run_names: Optional[Sequence[str]] = None,
    max_runs: Optional[int] = None,
    stratify: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load per-battle `chain.doc` + `chain.dump` ticks from `companion.jsonl` files.

    When `stratify=True` and `max_runs` is set, selects runs evenly across the sorted history
    plus the newest runs so B1 sees diverse maps, army sizes, and tasks.
    Returns `{run_name: [{"sec": float, "doc": dict, "dump": dict|None, "op": list|None, "start": dict|None}, ...]}`.
    """
    dirs = [Path(runs_dirs)] if isinstance(runs_dirs, (str, Path)) else [Path(p) for p in runs_dirs]
    candidates: List[Path] = []
    for d in dirs:
        if not d.exists():
            continue
        if (d / "companion.jsonl").is_file():
            candidates.append(d)
            continue
        for sub in sorted(d.iterdir()):
            if sub.is_dir() and (sub / "companion.jsonl").is_file():
                if run_names is not None and sub.name not in run_names:
                    continue
                candidates.append(sub)
    if max_runs is not None and len(candidates) > max_runs:
        if stratify:
            k_tot = int(max_runs)
            n_tail = min(max(4, k_tot // 3), k_tot)
            tail = candidates[-n_tail:]
            head_pool = candidates[:-n_tail]
            n_head = k_tot - len(tail)
            if n_head > 0 and head_pool:
                idxs = np.linspace(0, len(head_pool) - 1, min(n_head, len(head_pool)), dtype=int).tolist()
                head = [head_pool[i] for i in dict.fromkeys(idxs)]
            else:
                head = []
            candidates = head + tail
        else:
            candidates = candidates[-int(max_runs):]

    out: Dict[str, List[Dict[str, Any]]] = {}
    for run_dir in candidates:
        ticks: List[Dict[str, Any]] = []
        p = run_dir / "companion.jsonl"
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ch = rec.get("chain")
                if not isinstance(ch, dict):
                    continue
                doc = ch.get("doc")
                if not isinstance(doc, dict) or not doc.get("units"):
                    continue
                ticks.append({
                    "sec": float(ch.get("sec", rec.get("t", 0.0) / 1000.0)),
                    "doc": doc,
                    "dump": ch.get("dump"),
                    "op": ch.get("op"),
                    "start": ch.get("start"),
                })
        if ticks:
            out[run_dir.name] = ticks
    return out


def extract_live_tactic_rows(
    runs_dirs: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    run_names: Optional[Sequence[str]] = None,
    max_runs: int = 32,
) -> Dict[str, np.ndarray]:
    """Extract live 185-col tactic dump rows grouped by battle from `companion.jsonl`."""
    docs_by_run = load_live_companion_docs(runs_dirs, run_names=run_names, max_runs=max_runs)
    out: Dict[str, np.ndarray] = {}
    for run_name, ticks in docs_by_run.items():
        rows_b: List[np.ndarray] = []
        for tk in ticks:
            dmp = tk.get("dump")
            if not isinstance(dmp, dict) or "rows" not in dmp:
                continue
            arr = np.asarray(dmp["rows"], dtype=np.float32)
            msk = np.asarray(dmp.get("mask"), dtype=bool) if dmp.get("mask") is not None else None
            if arr.ndim == 3:
                if msk is not None and msk.shape == arr.shape[:2]:
                    arr = arr[msk]
                else:
                    arr = arr.reshape(-1, arr.shape[-1])
                if arr.shape[0] > 0:
                    rows_b.append(arr)
            elif arr.ndim == 2:
                if msk is not None and msk.ndim == 1 and msk.shape[0] == arr.shape[0]:
                    arr = arr[msk]
                if arr.shape[0] > 0:
                    rows_b.append(arr)
        if rows_b:
            out[run_name] = np.concatenate(rows_b, axis=0)
    return out
