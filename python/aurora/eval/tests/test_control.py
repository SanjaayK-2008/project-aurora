from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval import (  # noqa: E402
    CostModel,
    avellaneda_stoikov_quotes,
    cvar_optimize_weights,
    finite_difference_hjb_check,
    joint_mpc_decision,
    optimize_execution_schedule,
    twap_schedule,
)


def _model() -> CostModel:
    return CostModel(fee_bps=1.0, half_spread_bps=2.0, temporary_impact=0.01,
                     permanent_impact=0.001, sigma=1.0, unit_notional=100.0,
                     provenance="test_v1")


def test_twap_and_execution_optimizer_constraints() -> None:
    sched = twap_schedule(100.0, 5)
    assert np.allclose(sched, 20.0)
    with pytest.raises(ValueError):
        twap_schedule(100.0, 5, max_trade=10.0)
    trades, status = optimize_execution_schedule(80.0, 5, _model(), risk_lambda=1.0, max_trade=18.0)
    assert status["success"] is True
    assert abs(float(np.sum(trades)) - 80.0) < 1e-6
    assert np.all(trades >= -1e-9) and np.all(trades <= 18.0 + 1e-9)
    assert status["binding_max_trade"] is True


def test_joint_mpc_decision_feasible_and_refusal() -> None:
    dec = joint_mpc_decision(1, "d1", "X", 50.0, 4, _model(), 1e-3, "state_v1")
    assert dec.feasible is True and dec.action == "EXECUTE"
    assert "inventory_liquidation" in dec.binding_constraints
    assert len(dec.trades) == 4
    bad = joint_mpc_decision(1, "d2", "X", -1.0, 4, _model(), 1e-3, "state_v1")
    assert bad.feasible is False and bad.action == "REFUSE" and bad.refused_reason


def test_cvar_lp_recovers_dominant_asset_and_turnover_penalty() -> None:
    rng = np.random.default_rng(0)
    R = np.column_stack([np.full(200, 0.01), rng.normal(0.0, 0.02, 200)])
    w0 = np.array([0.5, 0.5])
    w_low, st_low = cvar_optimize_weights(R, w0, alpha=0.95, turnover_lambda=0.0)
    assert st_low["success"] is True
    assert w_low[0] > 0.9 and w_low[1] < 0.1
    w_high, st_high = cvar_optimize_weights(R, w0, alpha=0.95, turnover_lambda=10.0)
    assert st_high["success"] is True
    turnover_low = abs(w_low[0] - 0.5) + abs(w_low[1] - 0.5)
    turnover_high = abs(w_high[0] - 0.5) + abs(w_high[1] - 0.5)
    assert turnover_high <= turnover_low + 1e-6
    with pytest.raises(ValueError):
        cvar_optimize_weights(R, w0, alpha=1.0)


def test_avellaneda_stoikov_closed_form_limit_and_fd_check() -> None:
    r, half, spread = avellaneda_stoikov_quotes(mid=100.0, inventory=0.0, time_left=0.0,
                                                gamma=0.1, sigma=1.0, kappa=1.5)
    assert r == pytest.approx(100.0)
    assert half == pytest.approx((1.0 / 0.1) * np.log(1.0 + 0.1 / 1.5))
    assert spread == pytest.approx(2.0 * half)
    check = finite_difference_hjb_check()
    assert check["max_abs_fd_error"] < 1e-8
