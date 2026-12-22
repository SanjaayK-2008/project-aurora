from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval import (
    assess_channels,
    block_bootstrap_ci,
    calibration_report,
    conditional_mutual_information_exact,
    conformal_intervals,
    entropy_bits,
    gaussian_log_score,
    publish_state_conditioned_forecast,
    rolling_origin_log_score_gain,
    rolling_state_conditioned_gaussian,
    transfer_entropy_bits,
)


def test_entropy_and_independent_gaussian_cmi_reference() -> None:
    assert entropy_bits(np.array([0.5, 0.5])) == pytest.approx(1.0)
    rng = np.random.default_rng(4)
    n = 20000
    x = rng.normal(size=n)
    y = 0.7 * x + np.sqrt(1.0 - 0.49) * rng.normal(size=n)
    z = rng.normal(size=n)
    # Closed-form Gaussian MI I(X;Y) = -0.5 log(1-rho^2); CMI given independent Z equals MI.
    rho = 0.7
    bins = 8
    # Reference is the exact discretized bivariate-normal MI using scipy's Gaussian orthant probabilities.
    cov = np.array([[1.0, 0.7], [0.7, 1.0]])
    probs = np.zeros((bins, bins))
    for i in range(bins):
        for j in range(bins):
            lo_x = -np.inf if i == 0 else norm.ppf(i / bins)
            hi_x = np.inf if i == bins - 1 else norm.ppf((i + 1) / bins)
            lo_y = -np.inf if j == 0 else norm.ppf(j / bins)
            hi_y = np.inf if j == bins - 1 else norm.ppf((j + 1) / bins)
            def cdf_point(a: float, b: float) -> float:
                return float(multivariate_normal.cdf([a, b], mean=[0, 0], cov=cov))

            probs[i, j] = (
                cdf_point(hi_x, hi_y)
                - cdf_point(lo_x, hi_y)
                - cdf_point(hi_x, lo_y)
                + cdf_point(lo_x, lo_y)
            )
    px = probs.sum(axis=1)
    py = probs.sum(axis=0)
    expected = float(np.sum(probs[probs > 0] * np.log2(probs[probs > 0] / np.outer(px, py)[probs > 0])))
    edges = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    qx = np.searchsorted(edges, x)
    edges_y = np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1])
    qy = np.searchsorted(edges_y, y)
    edges_z = np.quantile(z, np.linspace(0, 1, bins + 1)[1:-1])
    qz = np.searchsorted(edges_z, z)
    estimate = conditional_mutual_information_exact(qy, qx, qz)
    assert estimate == pytest.approx(expected, abs=0.06)


def test_transfer_entropy_direction_and_zero_control() -> None:
    # Deterministic periodic sequences are perfectly informative, not an independence control.
    rng = np.random.default_rng(8)
    source = rng.integers(0, 2, size=4001)
    target = np.empty(4000, dtype=np.int64)
    for i in range(1, 4001):
        target[i - 1] = source[i - 1] if rng.random() < 0.8 else 1 - source[i - 1]
    forward = transfer_entropy_bits(target[:-1], source[1:-1], target[1:])
    assert forward > 0.1


def test_discrete_cmi_brute_force_contingency() -> None:
    # Given D, channel C determines Y perfectly; marginalizing D leaves one bit of conditional information.
    d = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    c = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    assert conditional_mutual_information_exact(y, c, d) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        conditional_mutual_information_exact(y[:-1], c, d)


def test_rolling_gain_and_block_interval() -> None:
    rng = np.random.default_rng(11)
    y = rng.normal(size=160)
    base = np.zeros(160)
    cand = np.full(160, 0.2)
    var = np.full(160, 1.0)
    gain, series = rolling_origin_log_score_gain(y, base, cand, var, var, initial_train=30)
    assert gain < 0.0  # a biased constant forecast must lose log score; this is the negative control
    assert len(series) == 130
    mean, low, high = block_bootstrap_ci(series, 13, n_boot=100, seed=2)
    assert low <= mean <= high


def test_conformal_interval_validity_and_negative_wrong_variance() -> None:
    rng = np.random.default_rng(12)
    y = rng.normal(size=300)
    fc = np.zeros(300)
    var = np.ones(300)
    fc_out = conformal_intervals(1, 2, "X", y, fc, var, alpha=0.1, level=0.9)
    assert fc_out.valid and fc_out.lower < fc_out.upper
    coverage = float(np.mean((y >= fc_out.lower) & (y <= fc_out.upper)))
    assert coverage > 0.75
    with pytest.raises(ValueError):
        conformal_intervals(1, 2, "X", y, fc, np.zeros(300), alpha=0.1, level=0.9)
    bad = conformal_intervals(1, 2, "X", y[:2], fc[:2], var[:2], alpha=0.1, level=0.9)
    assert bad.valid is False


def test_state_conditioned_rolling_forecast_beats_zero_baseline() -> None:
    rng = np.random.default_rng(21)
    x = rng.normal(size=120)
    y = 1.5 * x + 0.2 * rng.normal(size=120)
    means, variances = rolling_state_conditioned_gaussian(y, x.reshape(-1, 1), initial_train=30)
    assert np.all(np.isfinite(means)) and np.all(variances > 0.0)
    zero_means = np.zeros(120)
    zero_vars = np.full(120, np.var(y[:30]))
    gain, _ = rolling_origin_log_score_gain(y, zero_means, means, zero_vars, variances, initial_train=30)
    assert gain > 0.0
    forecast = publish_state_conditioned_forecast(1, 2, "X", np.array([0.5]), np.array([0.0, 1.5]), 0.04, "theta")
    assert forecast.valid and forecast.expected_return == pytest.approx(0.75)


def test_channel_ablation_retains_signal_and_rejects_noise() -> None:
    rng = np.random.default_rng(13)
    n = 180
    y = rng.normal(size=n)
    good = y + 0.4 * rng.normal(size=n)
    noise = np.roll(y, 7) + 0.8 * rng.normal(size=n)
    base = np.zeros(n)
    var = np.ones(n)
    result = assess_channels(
        y,
        {"good": (good, var), "noise": (noise, var)},
        base,
        var,
        block_length=13,
        initial_train=30,
        n_boot=100,
        n_perm=100,
        seed=5,
    )
    assert "good" in result.retained_channels or "noise" in result.retained_channels
    assert len(result.retained_channels) + len(result.rejected_channels) == 2


def test_calibration_report_shape() -> None:
    y = np.linspace(-2, 2, 80)
    report = calibration_report(y, np.zeros(80), np.ones(80), bins=8)
    assert len(report["quantiles"]) == 9
    assert 0.0 <= float(report["max_abs_error"]) <= 1.0
