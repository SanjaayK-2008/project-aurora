from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval.governance import (  # noqa: E402
    KillSwitchEngaged,
    OrderIntent,
    PortfolioRecommendation,
    ResearchSignal,
    RiskGate,
    pre_trade_check,
)
from aurora.eval.risk import RiskLimits  # noqa: E402


def _order(notional_price: float = 100.0, qty: float = 1.0) -> OrderIntent:
    return OrderIntent("BTCUSDT-SYNTH", 1, qty, notional_price, "strat_a", 1_000)


def _rec(order: OrderIntent | None = None) -> PortfolioRecommendation:
    order = order or _order()
    return PortfolioRecommendation("rec_1", "sig_1", order, "test rationale")


def _gate(**kw) -> RiskGate:
    limits = RiskLimits(max_gross_notional=kw.pop("max_gross_notional", 1e9),
                        max_var=kw.pop("max_var", 1e9), max_cvar=kw.pop("max_cvar", 1e9),
                        provenance="test")
    return RiskGate(limits, **kw)


def test_authorize_permits_clean_order() -> None:
    gate = _gate()
    auth = gate.authorize(_rec(), returns_history=[0.001, -0.002] * 50)
    assert auth.permitted is True
    assert auth.reasons == ()
    permit = gate.issue_execution_permit(auth, now_ts_ns=1_000)
    assert permit.order.instrument_id == "BTCUSDT-SYNTH"


def test_breach_denies_and_blocks_permit() -> None:
    gate = _gate(max_order_notional=50.0)
    auth = gate.authorize(_rec(), returns_history=[0.0, 0.01] * 50)
    assert auth.permitted is False
    assert "ORDER_NOTIONAL_LIMIT" in auth.reasons
    with pytest.raises(PermissionError):
        gate.issue_execution_permit(auth, now_ts_ns=1_000)


def test_kill_switch_fail_closed() -> None:
    gate = _gate()
    auth = gate.authorize(_rec(), returns_history=[0.0, 0.01] * 50)
    assert auth.permitted
    gate.engage_kill_switch("test halt")
    auth2 = gate.authorize(_rec(), returns_history=[0.0, 0.01] * 50)
    assert auth2.permitted is False
    assert "KILL_SWITCH" in auth2.reasons
    with pytest.raises(KillSwitchEngaged):
        gate.issue_execution_permit(auth, now_ts_ns=1_000)


def test_expired_authorization_rejected() -> None:
    gate = _gate(auth_ttl_ns=10)
    auth = gate.authorize(_rec(), returns_history=[0.0, 0.01] * 50)
    with pytest.raises(PermissionError, match="expired"):
        gate.issue_execution_permit(auth, now_ts_ns=1_000 + 11)


def test_gross_exposure_accumulates() -> None:
    gate = _gate(max_gross_exposure=150.0)
    gate.authorize(_rec(_order(qty=1.0, notional_price=100.0)), returns_history=[0.0, 0.01] * 50)
    gate.register_fill(100.0)
    auth = gate.authorize(_rec(_order(qty=1.0, notional_price=100.0)), returns_history=[0.0, 0.01] * 50)
    assert auth.permitted is False
    assert "GROSS_EXPOSURE_LIMIT" in auth.reasons


def test_pre_trade_check_position_limit() -> None:
    order = _order(qty=5.0)
    ok, reasons = pre_trade_check(order, positions={"BTCUSDT-SYNTH": 3.0}, max_position_qty=6.0)
    assert not ok and "POSITION_LIMIT" in reasons
    ok2, _ = pre_trade_check(order, positions={"BTCUSDT-SYNTH": 0.0}, max_position_qty=6.0)
    assert ok2
    ok3, reasons3 = pre_trade_check(order, blocked_instruments=["BTCUSDT-SYNTH"])
    assert not ok3 and "INSTRUMENT_BLOCKED" in reasons3


def test_signal_recommendation_chain_types() -> None:
    sig = ResearchSignal("s1", "BTCUSDT-SYNTH", 1, 0.7, "model_v1")
    assert sig.direction == 1
    rec = PortfolioRecommendation("r1", sig.signal_id, _order(), "because")
    assert rec.signal_id == "s1"
