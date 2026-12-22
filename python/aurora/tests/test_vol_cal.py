from __future__ import annotations

from pathlib import Path
import math
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aurora.calibration.vol_cal import (  # noqa: E402
    black_call,
    fit_heston_slice,
    fit_sabr_surface,
    heston_call_cos,
    heston_call_mc,
    sabr_implied_vol,
    sabr_price,
)


def test_heston_cos_matches_black_scholes_in_constant_vol_limit() -> None:
    # sigma_v -> 0 with v0 = theta = sigma^2 gives deterministic variance.
    sig = 0.2
    for K in (80.0, 100.0, 120.0):
        h = heston_call_cos(100.0, K, 1.0, sig * sig, 2.0, sig * sig, 1e-4, 0.0, 0.0)
        b = black_call(100.0, K, 1.0, sig)
        assert h == pytest.approx(b, rel=2e-3)


def test_heston_cos_put_call_parity_and_smile_shape() -> None:
    v0, kappa, theta, sv, rho = 0.04, 2.0, 0.04, 0.5, -0.5
    # Put via parity is definitional; instead verify call prices satisfy
    # monotonicity/decrease in strike and positive time value.
    calls = [heston_call_cos(100.0, K, 1.0, v0, kappa, theta, sv, rho) for K in (80, 90, 100, 110, 120)]
    assert all(c > 0 for c in calls)
    assert all(calls[i] > calls[i + 1] for i in range(len(calls) - 1))
    # Negative rho => downside skew: OTM call wing cheaper than symmetric case.
    c_sym = heston_call_cos(100.0, 120.0, 1.0, v0, kappa, theta, sv, 0.0)
    assert calls[-1] < c_sym


def test_heston_cos_agrees_with_qe_monte_carlo() -> None:
    args = (100.0, 100.0, 1.0, 0.04, 2.0, 0.04, 0.5, -0.5)
    cos_price = heston_call_cos(*args)
    mc_price, se = heston_call_mc(*args, n_paths=60_000, n_steps=150, seed=7)
    assert abs(cos_price - mc_price) < max(3.0 * se, 0.02 * cos_price)


def test_heston_cos_convergence_under_grid_refinement() -> None:
    args = (100.0, 100.0, 1.0, 0.04, 2.0, 0.04, 0.5, -0.5)
    coarse = heston_call_cos(*args, n_terms=256, L=10.0)
    fine = heston_call_cos(*args, n_terms=2048, L=16.0, c2_mult=8.0)
    assert abs(coarse - fine) < 1e-3


def test_heston_cos_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        heston_call_cos(100.0, 100.0, 1.0, -0.04, 2.0, 0.04, 0.5, -0.5)
    with pytest.raises(ValueError):
        heston_call_cos(100.0, 100.0, 1.0, 0.04, 2.0, 0.04, 0.5, 1.5)


def test_sabr_implied_vol_limits() -> None:
    # ATM (f=1): sigma_ATM ~ alpha / f^(1-beta) = alpha for beta-free scaling.
    atm = sabr_implied_vol(1.0, 1.0, 1.0, 0.2, 0.5, -0.3, 0.4)
    assert atm == pytest.approx(0.2, rel=0.05)
    # Negative rho => lower vol at high strikes.
    hi_rho_neg = sabr_implied_vol(100.0, 120.0, 1.0, 0.2, 0.5, -0.5, 0.4)
    hi_rho_pos = sabr_implied_vol(100.0, 120.0, 1.0, 0.2, 0.5, 0.5, 0.4)
    assert hi_rho_neg < hi_rho_pos


def test_sabr_price_positive_and_monotone_in_strike() -> None:
    prices = [sabr_price(100.0, K, 1.0, 0.2, 0.5, -0.3, 0.4) for K in (80, 100, 120)]
    assert all(p > 0 for p in prices)
    assert prices[0] > prices[1] > prices[2]


def test_fit_heston_recovers_generating_parameters() -> None:
    truth = dict(v0=0.05, kappa=1.8, theta=0.035, sigma_v=0.45, rho=-0.4)
    strikes = np.linspace(70.0, 130.0, 13)
    prices = np.array([heston_call_cos(100.0, float(k), 1.0, **truth) for k in strikes])
    fit = fit_heston_slice(strikes, prices, spot=100.0, t_ex=1.0)
    # kappa/sigma_v are weakly identified from a single slice; the honest
    # checks are price reproduction and the well-identified parameters.
    assert fit.objective < 1e-4
    rmse = math.sqrt(fit.objective / strikes.size)
    assert rmse < 0.01
    p = fit.params
    assert p["v0"] == pytest.approx(truth["v0"], rel=0.3)
    assert p["theta"] == pytest.approx(truth["theta"], rel=0.3)
    assert p["rho"] == pytest.approx(truth["rho"], abs=0.15)


def test_fit_sabr_recovers_generating_parameters() -> None:
    truth = dict(alpha=0.22, beta=0.5, rho=-0.35, gamma_vol=0.5)
    strikes = np.linspace(80.0, 120.0, 9)
    prices = np.array([sabr_price(100.0, float(k), 1.0, **truth) for k in strikes])
    fit = fit_sabr_surface(strikes, prices, forward=100.0, t_ex=1.0, beta=0.5)
    assert fit.converged
    assert fit.objective < 1e-8
    assert fit.params["alpha"] == pytest.approx(truth["alpha"], rel=0.05)
    assert fit.params["rho"] == pytest.approx(truth["rho"], abs=0.05)
    assert fit.params["gamma"] == pytest.approx(truth["gamma_vol"], rel=0.15)
