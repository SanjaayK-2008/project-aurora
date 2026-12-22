from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

Measure = Literal["P", "Q"]


class MeasureMismatchError(ValueError):
    """Raised when a P-measure quantity is supplied where Q is required, or vice versa."""


class StaleInputError(ValueError):
    """Raised when valuation, forecast, and market inputs are not synchronous."""


@dataclass(frozen=True)
class TypedQuantity:
    measure: Measure
    value: float
    std: float
    unit: str
    data_kind: str

    def __post_init__(self) -> None:
        if self.measure not in {"P", "Q"}:
            raise MeasureMismatchError("measure must be 'P' or 'Q'")
        if not math.isfinite(self.value) or not math.isfinite(self.std) or self.std < 0.0:
            raise ValueError("quantity value/std must be finite and std non-negative")
        if not self.unit:
            raise ValueError("quantity unit is required")


@dataclass(frozen=True)
class MarketQuote:
    bid: float
    ask: float
    data_kind: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.bid) and math.isfinite(self.ask)) or self.bid < 0.0 or self.ask < self.bid:
            raise ValueError("market quote must satisfy 0 <= bid <= ask")

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def half_spread(self) -> float:
        return 0.5 * (self.ask - self.bid)


@dataclass(frozen=True)
class UnifiedAssessment:
    instrument_id: str
    ts_asof_ns: int
    q_price: TypedQuantity
    p_expected_payoff: TypedQuantity
    risk_premium: TypedQuantity
    market_quote: MarketQuote
    relative_value_gap: float
    net_edge: float
    uncertainty: float
    abstain: bool
    reason: str
    attribution: dict[str, float]
    data_kind: str
    theta_id: str
    model_version: str

    def to_dict(self) -> dict[str, object]:
        return {
            "instrument_id": self.instrument_id,
            "ts_asof_ns": self.ts_asof_ns,
            "q_price": {"measure": self.q_price.measure, "value": self.q_price.value, "std": self.q_price.std, "unit": self.q_price.unit},
            "p_expected_payoff": {"measure": self.p_expected_payoff.measure, "value": self.p_expected_payoff.value, "std": self.p_expected_payoff.std, "unit": self.p_expected_payoff.unit},
            "risk_premium": {"measure": self.risk_premium.measure, "value": self.risk_premium.value, "std": self.risk_premium.std, "unit": self.risk_premium.unit},
            "market_quote": {"bid": self.market_quote.bid, "ask": self.market_quote.ask, "mid": self.market_quote.mid, "half_spread": self.market_quote.half_spread},
            "relative_value_gap": self.relative_value_gap,
            "net_edge": self.net_edge,
            "uncertainty": self.uncertainty,
            "abstain": self.abstain,
            "reason": self.reason,
            "attribution": self.attribution,
            "data_kind": self.data_kind,
            "theta_id": self.theta_id,
            "model_version": self.model_version,
        }


def _require_measure(q: TypedQuantity, expected: Measure, name: str) -> None:
    if q.measure != expected:
        raise MeasureMismatchError(f"{name} must be measure {expected}, got {q.measure}")


def _require_unit(q1: TypedQuantity, q2: TypedQuantity) -> None:
    if q1.unit != q2.unit:
        raise ValueError(f"unit mismatch: {q1.unit} vs {q2.unit}; quantities are not commensurate")


def unified_assessment(
    instrument_id: str,
    ts_asof_ns: int,
    q_price: TypedQuantity,
    p_expected_payoff: TypedQuantity,
    market_quote: MarketQuote,
    cost_bps: float,
    model_error: float,
    theta_id: str,
    model_version: str,
    abstain_z: float = 1.645,
    timestamps: dict[str, int] | None = None,
    max_skew_ns: int = 1_000_000_000,
) -> UnifiedAssessment:
    """Combine Q valuation, P expected payoff, risk premium and relative value without mixing measures.

    relative_value_gap = market_mid - q_price (positive means market rich vs model).
    net_edge = relative_value_gap - half_spread - proportional cost - model_error allowance.
    Abstains when |net_edge| <= abstain_z * propagated uncertainty or inputs are stale/missing.
    """
    _require_measure(q_price, "Q", "q_price")
    _require_measure(p_expected_payoff, "P", "p_expected_payoff")
    _require_unit(q_price, p_expected_payoff)
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError("cost_bps must be finite and non-negative")
    if not math.isfinite(model_error) or model_error < 0.0:
        raise ValueError("model_error must be finite and non-negative")
    if not math.isfinite(abstain_z) or abstain_z < 0.0:
        raise ValueError("abstain_z must be finite and non-negative")
    if timestamps:
        for name, ts in timestamps.items():
            if abs(int(ts) - int(ts_asof_ns)) > max_skew_ns:
                raise StaleInputError(f"stale input '{name}': skew {abs(int(ts)-int(ts_asof_ns))}ns > {max_skew_ns}ns")

    # Risk premium is P-measure expected discounted payoff minus Q-model price, in price units.
    rp_value = p_expected_payoff.value - q_price.value
    rp_std = math.sqrt(p_expected_payoff.std ** 2 + q_price.std ** 2)
    risk_premium = TypedQuantity("P", rp_value, rp_std, q_price.unit, p_expected_payoff.data_kind)

    gap = market_quote.mid - q_price.value
    cost = market_quote.mid * cost_bps * 1e-4
    net_edge = gap - market_quote.half_spread - cost - model_error
    uncertainty = math.sqrt(q_price.std ** 2 + p_expected_payoff.std ** 2 + model_error ** 2 + (market_quote.half_spread ** 2))
    abstain = abs(net_edge) <= abstain_z * uncertainty
    reason = "uncertainty_exceeds_edge" if abstain else "edge_exceeds_uncertainty"
    data_kind = "SYNTHETIC" if "SYNTHETIC" in {q_price.data_kind, p_expected_payoff.data_kind, market_quote.data_kind} else "REAL"

    return UnifiedAssessment(
        instrument_id=instrument_id,
        ts_asof_ns=ts_asof_ns,
        q_price=q_price,
        p_expected_payoff=p_expected_payoff,
        risk_premium=risk_premium,
        market_quote=market_quote,
        relative_value_gap=gap,
        net_edge=net_edge,
        uncertainty=uncertainty,
        abstain=abstain,
        reason=reason,
        attribution={
            "market_mid": market_quote.mid,
            "q_model_price": q_price.value,
            "p_expected_payoff": p_expected_payoff.value,
            "risk_premium": rp_value,
            "relative_value_gap": gap,
            "half_spread": market_quote.half_spread,
            "transaction_cost": cost,
            "model_error_allowance": model_error,
            "net_edge": net_edge,
        },
        data_kind=data_kind,
        theta_id=theta_id,
        model_version=model_version,
    )


def portfolio_assessment(
    assessments: list[UnifiedAssessment],
    abstain_z: float = 1.645,
) -> dict[str, object]:
    """Aggregate synchronous instrument assessments.

    ASSUMPTION: pricing/forecast errors are independent across instruments; if that assumption fails,
    callers must supply a covariance-aware assessment instead. Any single abstention blocks portfolio action.
    """
    if not assessments:
        raise ValueError("at least one assessment is required")
    ts = {a.ts_asof_ns for a in assessments}
    if len(ts) != 1:
        raise StaleInputError("portfolio assessments must share one synchronous timestamp")
    net_edge = float(sum(a.net_edge for a in assessments))
    uncertainty = float(math.sqrt(sum(a.uncertainty ** 2 for a in assessments)))
    abstain = any(a.abstain for a in assessments) or abs(net_edge) <= abstain_z * uncertainty
    return {
        "n_instruments": len(assessments),
        "ts_asof_ns": assessments[0].ts_asof_ns,
        "net_edge": net_edge,
        "uncertainty": uncertainty,
        "abstain": abstain,
        "reason": "constituent_abstention_or_uncertainty" if abstain else "portfolio_edge_exceeds_uncertainty",
        "data_kind": "SYNTHETIC" if any(a.data_kind == "SYNTHETIC" for a in assessments) else "REAL",
        "instrument_ids": [a.instrument_id for a in assessments],
    }
