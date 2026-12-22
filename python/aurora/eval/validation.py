"""Validation laboratory: walk-forward/expanding windows, purged-embargoed CV,
nested parameter selection, and Monte-Carlo parameter recovery."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def walk_forward_windows(
    n: int,
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    expanding: bool = False,
) -> list[tuple[slice, slice]]:
    """Chronological (train, test) window pairs.

    With expanding=False each train window has fixed train_size and slides forward;
    with expanding=True the train window grows from index 0. Test windows never
    overlap train windows and never precede them.
    """
    if n <= 0 or train_size < 2 or test_size < 1:
        raise ValueError("invalid window sizes")
    step = test_size if step is None else step
    if step < 1:
        raise ValueError("step must be >= 1")
    windows: list[tuple[slice, slice]] = []
    start = 0
    while True:
        train_start = 0 if expanding else start
        train_end = start + train_size
        test_start = train_end
        test_end = test_start + test_size
        if test_end > n:
            break
        windows.append((slice(train_start, train_end), slice(test_start, test_end)))
        start += step
    if not windows:
        raise ValueError("series too short for requested windows")
    return windows


def purged_kfold_indices(
    n: int,
    n_splits: int = 5,
    embargo: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold indices on contiguous blocks with purge and embargo gaps.

    For each fold, the test block is removed from train; `embargo` observations
    on each side of the test block are also excluded from train to prevent
    leakage from overlapping labels or serial dependence.
    """
    if n < n_splits * 3:
        raise ValueError("n too small for requested folds")
    if embargo < 0 or n_splits < 2:
        raise ValueError("invalid embargo or n_splits")
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_splits):
        test = np.arange(bounds[i], bounds[i + 1])
        train_mask = np.ones(n, dtype=bool)
        lo = max(0, bounds[i] - embargo)
        hi = min(n, bounds[i + 1] + embargo)
        train_mask[lo:hi] = False
        train = np.flatnonzero(train_mask)
        folds.append((train, test))
    return folds


def run_walk_forward(
    data: np.ndarray | Sequence[float],
    fit_predict: Callable[[np.ndarray, int], np.ndarray],
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    expanding: bool = False,
) -> dict[str, object]:
    """Run a chronological walk-forward evaluation.

    fit_predict(train_values, test_size) receives ONLY the training slice values
    and must return test_size predictions. Test windows never precede or overlap
    their training window, so out-of-sample predictions cannot leak future data.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 1:
        raise ValueError("data must be 1-D")
    windows = walk_forward_windows(arr.size, train_size=train_size, test_size=test_size, step=step, expanding=expanding)
    preds = np.full(arr.size, np.nan)
    covered: list[tuple[int, int]] = []
    for tr, te in windows:
        p = np.asarray(fit_predict(arr[tr], te.stop - te.start), dtype=float)
        if p.shape != (te.stop - te.start,):
            raise ValueError("fit_predict must return one prediction per test observation")
        preds[te] = p
        covered.append((te.start, te.stop))
    valid = ~np.isnan(preds)
    return {
        "predictions": preds,
        "valid_mask": valid,
        "n_windows": len(covered),
        "test_start": covered[0][0] if covered else None,
        "test_end": covered[-1][1] if covered else None,
        "windows": [(a, b) for a, b in covered],
    }


def nested_parameter_selection(
    data: np.ndarray | Sequence[float],
    param_grid: Sequence[dict[str, object]],
    score_fn: Callable[[np.ndarray, dict[str, object]], float],
    *,
    n_outer_splits: int = 5,
    inner_splits: int = 3,
    embargo: int = 0,
    minimize: bool = True,
) -> dict[str, object]:
    """Nested selection: choose parameters on inner purged folds, evaluate once on outer test.

    score_fn(train_values, params) -> score (higher is better unless minimize=True).
    The outer test fold is never used for parameter selection.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 1 or arr.size < n_outer_splits * 4:
        raise ValueError("insufficient data for nested selection")
    outer = purged_kfold_indices(arr.size, n_splits=n_outer_splits, embargo=embargo)
    oos_scores: list[float] = []
    chosen: list[dict[str, object]] = []
    for tr, te in outer:
        inner = purged_kfold_indices(tr.size, n_splits=inner_splits, embargo=embargo)
        best_params = None
        best_score = math.inf if minimize else -math.inf
        for params in param_grid:
            fold_scores = []
            for itr, ite in inner:
                sub_train = arr[tr][itr]
                s = float(score_fn(sub_train, params))
                fold_scores.append(s)
            agg = float(np.mean(fold_scores))
            if (minimize and agg < best_score) or (not minimize and agg > best_score):
                best_score = agg
                best_params = params
        if best_params is None:
            raise ValueError("empty parameter grid")
        chosen.append(best_params)
        oos_scores.append(float(score_fn(arr[te], best_params)))
    return {
        "chosen_params": chosen,
        "oos_scores": oos_scores,
        "mean_oos_score": float(np.mean(oos_scores)),
        "n_outer_folds": len(outer),
        "n_inner_folds": inner_splits,
        "embargo": int(embargo),
    }


def monte_carlo_parameter_recovery(
    simulate: Callable[[np.ndarray], np.ndarray],
    estimate: Callable[[np.ndarray], dict[str, float]],
    true_params: dict[str, float],
    *,
    n_sims: int = 100,
    seed: int = 0,
    param_names: Sequence[str] | None = None,
) -> dict[str, object]:
    """Parameter-recovery study: simulate -> estimate -> measure bias and coverage.

    simulate(rng, true_params) generates a synthetic series; estimate(series) returns a
    dict of parameter estimates. Reports bias, RMSE and empirical standard error
    per parameter. Coverage requires estimate() to also return '<name>_se'.
    """
    rng = np.random.default_rng(seed)
    names = list(param_names or true_params.keys())
    estimates = {k: [] for k in names}
    ses = {k: [] for k in names}
    for _ in range(n_sims):
        series = simulate(rng, true_params)
        est = estimate(series)
        for k in names:
            estimates[k].append(float(est[k]))
            if f"{k}_se" in est:
                ses[k].append(float(est[f"{k}_se"]))
    report: dict[str, object] = {"n_sims": int(n_sims), "seed": int(seed), "parameters": {}}
    for k in names:
        arr = np.asarray(estimates[k])
        truth = float(true_params[k])
        entry = {
            "true": truth,
            "mean_estimate": float(np.mean(arr)),
            "bias": float(np.mean(arr) - truth),
            "rmse": float(np.sqrt(np.mean((arr - truth) ** 2))),
            "std_error": float(np.std(arr, ddof=1)),
        }
        if ses[k]:
            se_arr = np.asarray(ses[k])
            covered = np.abs(arr - truth) <= 1.96 * se_arr
            entry["coverage_95"] = float(np.mean(covered))
            entry["mean_reported_se"] = float(np.mean(se_arr))
        report["parameters"][k] = entry  # type: ignore[index]
    return report
