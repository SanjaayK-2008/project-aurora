from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aurora.calibration.hawkes_cal import (  # noqa: E402
    fit_hawkes,
    hawkes_loglik,
    poisson_loglik,
    simulate_hawkes,
)


def test_simulate_hawkes_unmarked_reasonable_counts() -> None:
    times, marks = simulate_hawkes(mu=0.5, alpha=0.8, beta=2.0, T=100.0, seed=1)
    assert marks is None
    assert times.size > 30
    # Stationary mean intensity = mu / (1 - alpha/beta) = 0.5/0.6 ~ 0.833
    assert 40 < times.size < 140
    assert np.all(np.diff(times) > 0)


def test_simulate_hawkes_marked_returns_positive_marks() -> None:
    times, marks = simulate_hawkes(mu=0.5, alpha=0.5, beta=2.0, T=100.0,
                                   mark_mean=2.0, seed=2)
    assert marks is not None and marks.size == times.size
    assert np.all(marks > 0)


def test_simulate_hawkes_rejects_unstable() -> None:
    with pytest.raises(ValueError):
        simulate_hawkes(mu=0.5, alpha=3.0, beta=1.0, T=10.0)  # br = 3 > 1
    with pytest.raises(ValueError):
        simulate_hawkes(mu=0.0, alpha=0.5, beta=1.0, T=10.0)


def test_hawkes_loglik_poisson_limit_and_marked() -> None:
    times = np.cumsum(np.random.default_rng(0).exponential(2.0, 50)) + 0.01
    # alpha -> 0 with mu at the Poisson MLE reproduces the Poisson likelihood.
    T = float(times[-1]) + float(np.median(np.diff(times)))
    mu_hat = times.size / T
    ll_h = hawkes_loglik(times, None, mu=mu_hat, alpha=1e-9, beta=1.0)
    ll_p = poisson_loglik(times)
    assert ll_h == pytest.approx(ll_p, abs=1e-6)
    marks = np.full(times.size, 1.5)
    ll_m = hawkes_loglik(times, marks, mu=0.5, alpha=0.1, beta=1.0)
    assert np.isfinite(ll_m)


def test_fit_hawkes_recovers_parameters_and_beats_poisson() -> None:
    truth = dict(mu=0.6, alpha=0.9, beta=2.5)
    times, _ = simulate_hawkes(T=400.0, seed=3, **truth)
    fit = fit_hawkes(times, maxiter=800)
    assert fit.converged
    assert fit.log_likelihood > fit.poisson_log_likelihood
    assert fit.mu == pytest.approx(truth["mu"], rel=0.5)
    assert fit.beta == pytest.approx(truth["beta"], rel=0.5)
    assert fit.branching_ratio == pytest.approx(truth["alpha"] / truth["beta"], rel=0.4)
    # Goodness-of-fit should not be catastrophically rejected.
    assert fit.gof_ks_pvalue > 1e-4


def test_fit_hawkes_marked_recovers_branching() -> None:
    times, marks = simulate_hawkes(mu=0.5, alpha=0.6, beta=2.0, T=400.0,
                                   mark_mean=1.5, seed=5)
    fit = fit_hawkes(times, marks, marked=True, maxiter=800)
    assert fit.marked
    # True branching ratio = alpha * E[mark] / beta = 0.6*1.5/2 = 0.45
    assert fit.branching_ratio == pytest.approx(0.45, abs=0.15)
    assert fit.log_likelihood > fit.poisson_log_likelihood


def test_fit_hawkes_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        fit_hawkes([1.0, 2.0])  # too few / not increasing enough
    with pytest.raises(ValueError):
        fit_hawkes(np.array([1.0, 1.0, 2.0]))
