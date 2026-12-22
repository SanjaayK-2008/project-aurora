from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval import (  # noqa: E402
    MarketQuote,
    MeasureMismatchError,
    StaleInputError,
    TypedQuantity,
    portfolio_assessment,
    unified_assessment,
)


def _q(value=100.0, std=1.0):
    return TypedQuantity("Q", value, std, "USD", "SYNTHETIC")


def _p(value=101.0, std=1.0):
    return TypedQuantity("P", value, std, "USD", "SYNTHETIC")


def test_unified_assessment_typed_quantities_and_attribution() -> None:
    quote = MarketQuote(bid=99.0, ask=101.0, data_kind="SYNTHETIC")
    out = unified_assessment(
        "INST", 1000, _q(100.0, 0.5), _p(101.0, 0.5), quote,
        cost_bps=5.0, model_error=0.2, theta_id="th", model_version="mv1",
    )
    assert out.q_price.measure == "Q" and out.p_expected_payoff.measure == "P"
    assert out.risk_premium.measure == "P"
    assert out.relative_value_gap == pytest.approx(0.0)
    assert out.net_edge < 0.0  # half-spread + cost + model error consume the zero gap
    assert out.abstain is True
    assert out.data_kind == "SYNTHETIC"
    assert out.attribution["market_mid"] == pytest.approx(100.0)


def test_measure_mixing_is_blocked() -> None:
    quote = MarketQuote(99.0, 101.0, "SYNTHETIC")
    with pytest.raises(MeasureMismatchError):
        unified_assessment("X", 1, _p(100.0), _p(101.0), quote, 0.0, 0.0, "th", "mv")
    with pytest.raises(MeasureMismatchError):
        unified_assessment("X", 1, _q(100.0), _q(101.0), quote, 0.0, 0.0, "th", "mv")


def test_stale_inputs_rejected_and_unit_mismatch_rejected() -> None:
    quote = MarketQuote(99.0, 101.0, "SYNTHETIC")
    with pytest.raises(StaleInputError):
        unified_assessment("X", 1000, _q(), _p(), quote, 0.0, 0.0, "th", "mv", timestamps={"valuation": 1001}, max_skew_ns=0)
    bad_unit = TypedQuantity("P", 101.0, 1.0, "EUR", "SYNTHETIC")
    with pytest.raises(ValueError):
        unified_assessment("X", 1000, _q(), bad_unit, quote, 0.0, 0.0, "th", "mv")


def test_abstain_when_uncertainty_exceeds_edge_and_portfolio_blocks_on_constituent() -> None:
    quote = MarketQuote(90.0, 110.0, "SYNTHETIC")
    uncertain = unified_assessment(
        "U", 1000, _q(100.0, 20.0), _p(101.0, 20.0), quote,
        cost_bps=0.0, model_error=0.0, theta_id="th", model_version="mv1", abstain_z=1.0,
    )
    assert uncertain.abstain is True
    assert uncertain.reason == "uncertainty_exceeds_edge"
    with pytest.raises(ValueError):
        MarketQuote(102.0, 101.0, "SYNTHETIC")
    port = portfolio_assessment([uncertain, uncertain])
    assert port["abstain"] is True
