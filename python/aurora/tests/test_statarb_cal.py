"""Targeted tests for StatArb Python calibration (Engle-Granger, Johansen, Kalman EM, BH-FDR)."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from aurora.calibration.statarb_cal import (  # noqa: E402
    benjamini_hochberg_fdr,
    engle_granger_stat,
    johansen_trace_test,
    kalman_em_2d,
)


def test_cointegrated_vs_spurious_control() -> None:
    rng = np.random.default_rng(7)
    n = 400
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.7 * spread[t - 1] + rng.normal(0.0, 0.5)
    y_coint = 1.5 * x + spread
    y_spurious = np.cumsum(rng.normal(0.0, 1.0, n))

    eg_c = engle_granger_stat(y_coint, x)
    eg_s = engle_granger_stat(y_spurious, x)
    assert abs(eg_c["beta"] - 1.5) < 0.05
    assert eg_c["adf_t"] < eg_s["adf_t"] - 3.0  # cointegrated strongly more negative

    joh = johansen_trace_test(np.column_stack([y_coint, x]))
    assert joh["trace_stats"][0] > joh["trace_stats"][1]
    assert joh["eigenvalues"][0] > 0.1


def test_kalman_em_and_fdr() -> None:
    rng = np.random.default_rng(9)
    n = 200
    x = np.cumsum(rng.normal(0.0, 1.0, n)) + 50.0
    y = 1.2 * x + rng.normal(0.0, 0.4, n)
    em = kalman_em_2d(y, x, n_iter=6)
    assert em["q_var"] > 0.0 and em["r_var"] > 0.0
    assert abs(em["beta_end"] - 1.2) < 0.1

    flags = benjamini_hochberg_fdr([0.001, 0.02, 0.04, 0.5], alpha=0.05)
    assert flags == [True, True, False, False]
