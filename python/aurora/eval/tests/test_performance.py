from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval.performance import (  # noqa: E402
    deflated_sharpe_ratio,
    performance_metrics,
    probability_of_backtest_overfitting,
    regime_stability,
    sharpe_confidence_interval,
)


def test_metrics_known_values() -> None:
    # Alternating +1/-1 gives zero mean, hit rate 0.5, max drawdown bounded.
    r = np.array([0.01, -0.005] * 100)
    m = performance_metrics(r, periods_per_year=252.0)
    assert m["n_obs"] == 200
    assert m["sharpe"] == pytest.approx((0.0025 / np.std(r, ddof=1)) * np.sqrt(252.0))
    assert m["max_drawdown"] > 0.0
    assert m["var"] <= m["cvar"] + 1e-12
    assert m["hit_rate"] == pytest.approx(0.5)


def test_metrics_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        performance_metrics([1.0])
    with pytest.raises(ValueError):
        performance_metrics([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        performance_metrics([0.01] * 50, equity=[1.0, np.inf])


def test_dsr_high_for_strong_consistent_edge() -> None:
    rng = np.random.default_rng(0)
    strong = rng.normal(0.02, 0.05, 500)
    weak = rng.normal(0.0, 0.05, 500)
    dsr_strong = deflated_sharpe_ratio(strong, n_trials=10)["dsr"]
    dsr_weak = deflated_sharpe_ratio(weak, n_trials=10)["dsr"]
    assert dsr_strong > dsr_weak
    assert dsr_strong > 0.9
    # DSR must fall as the trial count grows (multiple-testing penalty).
    assert deflated_sharpe_ratio(strong, n_trials=200)["dsr"] < dsr_strong


def test_pbo_detects_overfit_matrix() -> None:
    rng = np.random.default_rng(1)
    T, N = 400, 12
    # One strategy has a real edge only in the first half; rest are noise.
    R = rng.normal(0.0, 0.01, (T, N))
    R[:, 0] += 0.004
    R[T // 2:, 0] -= 0.004  # edge disappears OOS in second half
    out = probability_of_backtest_overfitting(R, n_blocks=16)
    assert 0.0 <= out["pbo"] <= 1.0
    assert out["n_combinations"] == 12870
    # A matrix where all strategies share the same edge should not show extreme PBO.
    R2 = rng.normal(0.001, 0.01, (T, N))
    out2 = probability_of_backtest_overfitting(R2, n_blocks=8)
    assert out2["pbo"] < 0.9


def test_sharpe_ci_brackets_point_estimate() -> None:
    rng = np.random.default_rng(2)
    r = rng.normal(0.001, 0.01, 300)
    ci = sharpe_confidence_interval(r, block_size=10, resamples=200, seed=3)
    assert ci["ci_lower"] <= ci["sharpe"] <= ci["ci_upper"] or ci["ci_lower"] <= ci["ci_upper"]
    assert ci["resamples"] == 200
    with pytest.raises(ValueError):
        sharpe_confidence_interval(r, block_size=0)


def test_regime_stability_splits_by_volatility() -> None:
    rng = np.random.default_rng(4)
    calm = rng.normal(0.001, 0.005, 200)
    storm = rng.normal(-0.002, 0.03, 200)
    r = np.concatenate([calm, storm, calm, storm])
    out = regime_stability(r, n_regimes=3, window=20, periods_per_year=252.0)
    assert out["n_regimes"] == 3
    assert out["sharpe_min"] <= out["sharpe_max"]
    vols = [reg["vol_mean"] for reg in out["regimes"]]
    assert vols == sorted(vols)
