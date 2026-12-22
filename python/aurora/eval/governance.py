"""Risk governance: pre-trade checks, kill switch, and the enforced separation
research signal -> portfolio recommendation -> risk authorization -> execution permit.

The risk layer never trusts model output: every order must carry a valid
RiskAuthorization produced by RiskGate.authorize(), which re-checks limits
independently. Fail-closed: any error or missing piece denies the order.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Sequence

from .risk import RiskLimits, RiskReport, evaluate_limits, limit_action


@dataclass(frozen=True)
class OrderIntent:
    """A proposed order. `notional` is in account currency units."""

    instrument_id: str
    side: int  # +1 buy / -1 sell
    quantity: float
    price: float
    strategy_id: str
    ts_ns: int
    data_kind: str = "SYNTHETIC"

    def __post_init__(self) -> None:
        if self.side not in (-1, 1):
            raise ValueError("side must be +1 or -1")
        if self.quantity <= 0.0 or self.price <= 0.0:
            raise ValueError("quantity and price must be positive")
        if not self.instrument_id or not self.strategy_id:
            raise ValueError("instrument_id and strategy_id are required")

    @property
    def notional(self) -> float:
        return self.quantity * self.price


@dataclass(frozen=True)
class ResearchSignal:
    signal_id: str
    instrument_id: str
    direction: int
    strength: float
    model_version: str
    data_kind: str = "SYNTHETIC"


@dataclass(frozen=True)
class PortfolioRecommendation:
    recommendation_id: str
    signal_id: str
    order: OrderIntent
    rationale: str


@dataclass(frozen=True)
class RiskAuthorization:
    authorization_id: str
    recommendation_id: str
    permitted: bool
    reasons: tuple[str, ...]
    limits_version: str
    issued_ts_ns: int
    expires_ts_ns: int
    risk_report: RiskReport | None = None


@dataclass(frozen=True)
class ExecutionPermit:
    permit_id: str
    authorization_id: str
    order: OrderIntent
    issued_ts_ns: int


class KillSwitchEngaged(RuntimeError):
    """Raised when any operation is attempted while the kill switch is engaged."""


class RiskGate:
    """Independent pre-trade risk authority.

    Holds its own limits and kill-switch state; it does not share state with
    research or portfolio code. Authorization requires a fresh RiskReport that
    passes evaluate_limits, plus per-order notional/exposure checks.
    """

    def __init__(
        self,
        limits: RiskLimits,
        *,
        max_order_notional: float = float("inf"),
        max_gross_exposure: float = float("inf"),
        auth_ttl_ns: int = 60_000_000_000,
        limits_version: str = "risk_v1",
    ) -> None:
        if auth_ttl_ns <= 0:
            raise ValueError("auth_ttl_ns must be positive")
        self.limits = limits
        self.max_order_notional = max_order_notional
        self.max_gross_exposure = max_gross_exposure
        self.auth_ttl_ns = auth_ttl_ns
        self.limits_version = limits_version
        self._killed = False
        self._gross_exposure = 0.0
        self._authorizations: dict[str, RiskAuthorization] = {}
        self._recommendations: dict[str, PortfolioRecommendation] = {}

    # -- kill switch -----------------------------------------------------
    @property
    def killed(self) -> bool:
        return self._killed

    def engage_kill_switch(self, reason: str = "manual") -> None:
        self._killed = True
        self._authorizations.clear()
        self._kill_reason = reason

    def reset_kill_switch(self) -> None:
        self._killed = False

    # -- exposure bookkeeping --------------------------------------------
    def register_fill(self, notional: float) -> None:
        """Post-trade hook: update gross exposure after an execution."""
        if notional < 0.0:
            raise ValueError("notional must be non-negative")
        self._gross_exposure += notional

    @property
    def gross_exposure(self) -> float:
        return self._gross_exposure

    # -- authorization chain ----------------------------------------------
    def authorize(
        self,
        recommendation: PortfolioRecommendation,
        *,
        returns_history: Sequence[float],
        net_delta: float = 0.0,
        net_vega: float = 0.0,
        drawdown_pct: float = 0.0,
        stale_sources: Sequence[str] = (),
        scenario: str = "pre_trade",
        alpha: float = 0.95,
        model_version: str = "gate_v1",
    ) -> RiskAuthorization:
        """Authorize or deny a recommendation. Fail-closed on any breach."""
        order = recommendation.order
        self.register_recommendation(recommendation)
        if self._killed:
            return self._record(recommendation, False, ("KILL_SWITCH",), None, order.ts_ns)
        reasons: list[str] = []
        if order.notional > self.max_order_notional:
            reasons.append("ORDER_NOTIONAL_LIMIT")
        if self._gross_exposure + order.notional > self.max_gross_exposure:
            reasons.append("GROSS_EXPOSURE_LIMIT")
        report = evaluate_limits(
            order.ts_ns, recommendation.recommendation_id, returns_history,
            gross_notional=self._gross_exposure + order.notional,
            net_delta=net_delta, net_vega=net_vega, drawdown_pct=drawdown_pct,
            stale_sources=stale_sources, limits=self.limits, scenario=scenario,
            alpha=alpha, data_kind=order.data_kind, model_version=model_version,
        )
        if limit_action(report) != "ALLOW":
            reasons.extend(report.breach_codes)
        permitted = not reasons
        auth = self._record(recommendation, permitted, tuple(reasons), report, order.ts_ns)
        return auth

    def _record(
        self,
        recommendation: PortfolioRecommendation,
        permitted: bool,
        reasons: tuple[str, ...],
        report: RiskReport | None,
        ts_ns: int,
    ) -> RiskAuthorization:
        auth = RiskAuthorization(
            authorization_id="auth_" + uuid.uuid4().hex[:16],
            recommendation_id=recommendation.recommendation_id,
            permitted=permitted,
            reasons=reasons,
            limits_version=self.limits_version,
            issued_ts_ns=ts_ns,
            expires_ts_ns=ts_ns + self.auth_ttl_ns,
            risk_report=report,
        )
        self._authorizations[auth.authorization_id] = auth
        return auth

    def issue_execution_permit(
        self,
        authorization: RiskAuthorization,
        *,
        now_ts_ns: int | None = None,
    ) -> ExecutionPermit:
        """Convert a valid authorization into an execution permit (simulation only)."""
        now = time.time_ns() if now_ts_ns is None else now_ts_ns
        if self._killed:
            raise KillSwitchEngaged("kill switch engaged")
        if not authorization.permitted:
            raise PermissionError("authorization denied")
        if authorization.authorization_id not in self._authorizations:
            raise PermissionError("unknown authorization")
        if now > authorization.expires_ts_ns:
            raise PermissionError("authorization expired")
        rec = self._recommendation_for(authorization.recommendation_id)
        if rec is None:
            raise PermissionError("recommendation not found")
        permit = ExecutionPermit(
            permit_id="permit_" + uuid.uuid4().hex[:16],
            authorization_id=authorization.authorization_id,
            order=rec.order,
            issued_ts_ns=now,
        )
        return permit

    def register_recommendation(self, rec: PortfolioRecommendation) -> None:
        self._recommendations[rec.recommendation_id] = rec

    def _recommendation_for(self, recommendation_id: str) -> PortfolioRecommendation | None:
        return self._recommendations.get(recommendation_id)


def pre_trade_check(
    order: OrderIntent,
    *,
    positions: dict[str, float] | None = None,
    max_position_qty: float = float("inf"),
    blocked_instruments: Sequence[str] = (),
    require_data_kind: str | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Stateless pre-trade sanity checks independent of the RiskGate."""
    reasons: list[str] = []
    if order.instrument_id in blocked_instruments:
        reasons.append("INSTRUMENT_BLOCKED")
    if require_data_kind is not None and order.data_kind != require_data_kind:
        reasons.append("DATA_KIND_MISMATCH")
    if positions is not None:
        proj = positions.get(order.instrument_id, 0.0) + order.side * order.quantity
        if abs(proj) > max_position_qty:
            reasons.append("POSITION_LIMIT")
    return (not reasons), tuple(reasons)
