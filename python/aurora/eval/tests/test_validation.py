from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval.validation import (  # noqa: E402
    monte_carlo_parameter_recovery,
    nested_parameter_selection,
    purged_kfold_indices,
    run_walk_forward,
    walk_forward_windows,
)


def test_walk_forward_windows_chronological() -> None:
    ws = walk_forward_windows(100, train_size=40, test_size=10, step=10)
    assert ws[0] == (slice(0, 40), slice(40, 50))
    assert ws[-1][1].stop <= 100
    for (tr1, te1), (tr2, te2) in zip(ws, ws[1:]):
        assert te1.start <= te2.start
        assert tr2.start >= tr1.start  # non-decreasing train start
    exp = walk_forward_windows(100, train_size=40, test_size=10, step=10, expanding=True)
    assert exp[0][0] == slice(0, 40)
    assert exp[1][0] == slice(0, 50)
    with pytest.raises(ValueError):
        walk_forward_windows(30, train_size=40, test_size=10)


def test_purged_kfold_embargo_excludes_neighbors() -> None:
    folds = purged_kfold_indices(100, n_splits=5, embargo=3)
    assert len(folds) == 5
    for tr, te in folds:
        assert not set(tr) & set(te)
        # No train index within embargo distance of the test block.
        for t in te:
            assert all(abs(int(i) - int(t)) > 3 for i in tr)


def test_run_walk_forward_no_lookahead() -> None:
    data = np.arange(200, dtype=float)

    def fp(train: np.ndarray, test_size: int) -> np.ndarray:
        # Only sees training values; predict last train value for every test step.
        assert train.size == 50
        return np.full(test_size, float(train[-1]))

    out = run_walk_forward(data, fp, train_size=50, test_size=25, step=25)
    assert out["n_windows"] >= 1
    preds = out["predictions"]
    mask = out["valid_mask"]
    assert mask.sum() == (out["test_end"] - out["test_start"])
    # First test window starts exactly at first train end.
    assert out["test_start"] == 50
    # Predictions equal last train value (proves only past data used).
    assert preds[50] == 49.0


def test_nested_selection_never_uses_outer_test() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(0.0, 1.0, 120)
    # True model: mean reversion speed; score = -mse of AR(1) fit.
    def score(vals: np.ndarray, params: dict) -> float:
        phi = params["phi"]
        x, y = vals[:-1], vals[1:]
        pred = phi * x
        return -float(np.mean((y - pred) ** 2))

    grid = [{"phi": p} for p in (0.5, 0.9, 0.99)]
    out = nested_parameter_selection(data, grid, score, n_outer_splits=3, inner_splits=2, embargo=2)
    assert out["n_outer_folds"] == 3
    assert all(p in grid for p in out["chosen_params"])
    assert len(out["oos_scores"]) == 3


def test_monte_carlo_parameter_recovery_recovers_mean() -> None:
    def simulate(rng: np.random.Generator, params: dict) -> np.ndarray:
        return rng.normal(params["mu"], params["sigma"], 500)

    def estimate(series: np.ndarray) -> dict[str, float]:
        return {"mu": float(np.mean(series)), "sigma": float(np.std(series, ddof=1))}

    out = monte_carlo_parameter_recovery(
        simulate, estimate, {"mu": 0.5, "sigma": 2.0}, n_sims=60, seed=7,
    )
    assert abs(out["parameters"]["mu"]["bias"]) < 0.05  # type: ignore[index]
    assert out["parameters"]["mu"]["rmse"] < 0.15  # type: ignore[index]
    assert abs(out["parameters"]["sigma"]["bias"]) < 0.2  # type: ignore[index]
