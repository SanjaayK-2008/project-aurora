from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval import (  # noqa: E402
    RiskLimits,
    apply_stress,
    counterfactual_loss,
    christoffersen_independence,
    evaluate_limits,
    evt_pot_cvar,
    greek_attribution,
    historical_var_cvar,
    kupiec_pof,
    limit_action,
    parametric_var_cvar,
    shrinkage_covariance,
)


def test_historical_var_cvar_gaussian_reference_and_ordering() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.02, 5000)
    var, cvar, n = historical_var_cvar(r, 0.95)
    pvar, pcvar = parametric_var_cvar(r, 0.95)
    assert cvar >= var
    assert var == pytest.approx(pvar, rel=0.25)
    assert cvar == pytest.approx(pcvar, rel=0.25)
    assert n > 0


def test_evt_pot_support_gate_and_gpd_fit() -> None:
    rng = np.random.default_rng(4)
    small = rng.normal(size=50)
    out_small = evt_pot_cvar(small, alpha=0.95, min_exceedances=30)
    assert out_small["supported"] is False
    # Heavy-tailed synthetic: normal body + Pareto tail.
    body = rng.normal(0.0, 0.01, 4000)
    tail = -(0.05 + rng.pareto(2.5, 800) * 0.02)
    r = np.concatenate([body, tail])
    out = evt_pot_cvar(r, alpha=0.95, threshold_quantile=0.85, min_exceedances=50)
    assert out["supported"] is True
    assert out["xi"] > 0.0
    assert float(out["cvar_estimate"]) > 0.0


def test_shrinkage_covariance_and_greeks() -> None:
    rng = np.random.default_rng(5)
    R = rng.normal(size=(200, 3))
    cov = shrinkage_covariance(R, 0.3)
    assert cov.shape == (3, 3)
    assert np.allclose(cov, cov.T)
    g = {"delta": 10.0, "gamma": 2.0, "vega": 5.0, "theta": -1.0}
    s = {"dS": 0.5, "dSigma": 0.1, "dt_years": 0.25}
    attr = greek_attribution(g, s)
    assert attr["total"] == pytest.approx(10*0.5 + 0.5*2*0.25 + 5*0.1 - 0.25)


def test_stress_counterfactual_and_limits_block_breach() -> None:
    rng = np.random.default_rng(6)
    R = rng.normal(0.0, 0.01, (300, 2))
    stressed = apply_stress(R, "volatility_jump")
    assert np.std(stressed) > np.std(R)
    cf = counterfactual_loss(R, stressed, np.array([0.5, 0.5]))
    assert cf["incremental_loss"] != 0.0
    r = rng.normal(0.0, 0.02, 1000)
    report = evaluate_limits(
        1, "d1", r, gross_notional=200.0, net_delta=0.0, net_vega=0.0,
        drawdown_pct=1.0, stale_sources=(), limits=RiskLimits(max_gross_notional=100.0),
    )
    assert report.approved is False
    assert "GROSS_NOTIONAL_LIMIT" in report.breach_codes
    assert limit_action(report) == "BLOCK"
    ok = evaluate_limits(1, "d2", r, 50.0, 0.0, 0.0, 1.0, (), RiskLimits(max_gross_notional=100.0))
    assert ok.approved is True and limit_action(ok) == "ALLOW"


def test_coverage_tests_sanity() -> None:
    assert kupiec_pof(5, 100, 0.05) > 0.01
    assert christoffersen_independence([0,0,1,0,0,1,0,0,1,0]) > 0.0
    with pytest.raises(ValueError):
        historical_var_cvar([1.0], 0.95)


def test_empirical_tail_mass_and_bootstrap() -> None:
    from aurora.eval.risk import historical_risk_interval

    var, cvar, _ = historical_var_cvar([0, 0, -2, -10], 0.625)
    assert var == 2
    assert cvar == pytest.approx((10 + 0.5 * 2) / 1.5)
    a = historical_risk_interval([0, 0, -2, -10], resamples=40, block_size=2, seed=4)
    assert a == historical_risk_interval([0, 0, -2, -10], resamples=40, block_size=2, seed=4)
    assert a["cvar"][0] <= a["cvar"][1]
    assert kupiec_pof(0, 100, 0.05) < 0.01
