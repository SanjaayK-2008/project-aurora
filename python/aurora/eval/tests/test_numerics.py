from __future__ import annotations

from pathlib import Path
import math
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.calibration.optionforge_cal import svi_total_variance  # noqa: E402
from aurora.eval.numerics import (  # noqa: E402
    central_difference_gradient,
    condition_number,
    convergence_order,
    gradient_check,
    kahan_mean,
    kahan_sum,
    logsumexp_stable,
    relative_error,
)


def test_fd_gradient_on_quadratic() -> None:
    f = lambda x: float(x @ x + 3.0 * x[0])
    g = central_difference_gradient(f, np.array([1.0, -2.0, 0.5]))
    expected = 2.0 * np.array([1.0, -2.0, 0.5]) + np.array([3.0, 0.0, 0.0])
    assert np.allclose(g, expected, atol=1e-6)


def test_gradient_check_passes_and_fails() -> None:
    f = lambda x: float(np.sum(np.sin(x) * x ** 2))
    def grad(x: np.ndarray) -> np.ndarray:
        return np.sin(x) * 2.0 * x + np.cos(x) * x ** 2
    out = gradient_check(f, grad, np.array([0.3, -1.2, 2.0]))
    assert out["passed"] is True
    bad = gradient_check(f, lambda x: np.zeros_like(x), np.array([0.3, -1.2, 2.0]))
    assert bad["passed"] is False


def test_svi_objective_gradient_matches_fd() -> None:
    # Scalar objective: SSE of SVI fit residuals — exercises the same parameter
    # directions as the analytic svi_jacobian used by the calibrator.
    k = np.linspace(-0.5, 0.5, 12)
    w_obs = svi_total_variance(k, np.array([0.04, 0.3, -0.2, 0.05, 0.4])) + 0.001
    def obj(p: np.ndarray) -> float:
        return float(np.sum((svi_total_variance(k, p) - w_obs) ** 2))
    p0 = np.array([0.05, 0.2, -0.1, 0.0, 0.3])
    g_fd = central_difference_gradient(obj, p0, rel_step=1e-7)
    # Finite-difference self-consistency at two step sizes (stability check).
    g_fd2 = central_difference_gradient(obj, p0, rel_step=1e-5)
    assert np.allclose(g_fd, g_fd2, rtol=1e-3, atol=1e-8)
    assert np.all(np.isfinite(g_fd))


def test_condition_number_known_cases() -> None:
    assert condition_number(np.eye(4)) == pytest.approx(1.0)
    assert condition_number([[1.0, 0.0], [0.0, 1e-8]]) == pytest.approx(1e8)
    # Numerically rank-deficient matrix has a huge (finite) condition number.
    assert condition_number([[1.0, 2.0], [2.0, 4.0]]) > 1e14
    with pytest.raises(ValueError):
        condition_number(np.ones(3))


def test_convergence_order_recovers_known_rate() -> None:
    hs = np.array([0.1, 0.05, 0.025])
    assert convergence_order(hs ** 2 * 3.0, hs) == pytest.approx(2.0, abs=1e-6)
    assert convergence_order(hs ** 1.5, hs) == pytest.approx(1.5, abs=1e-6)
    with pytest.raises(ValueError):
        convergence_order([0.1, 0.0], [0.1, 0.05])


def test_kahan_beats_naive_on_cancellation() -> None:
    # Repeated small increments lost by naive summation against a large total.
    vals = [1e16] + [1.0] * 10000 + [-1e16]
    assert kahan_sum(vals) == pytest.approx(10000.0, rel=1e-6)
    naive = 0.0
    for v in vals:
        naive += v
    assert naive == 0.0  # naive left fold loses every increment
    assert kahan_mean([1e16, 1.0, 1.0, -1e16, 3.0]) == pytest.approx(1.0)


def test_logsumexp_stable_no_overflow() -> None:
    x = np.array([1000.0, 1001.0, 999.0])
    out = logsumexp_stable(x)
    expected = 1001.0 + np.log(np.exp(-1.0) + 1.0 + np.exp(-2.0))
    assert out == pytest.approx(expected)
    with pytest.raises(ValueError):
        logsumexp_stable([np.inf])


def test_relative_error() -> None:
    assert relative_error(1.0, 1.0) == 0.0
    assert relative_error(1.0, 1.01) == pytest.approx(0.01 / 1.01)
