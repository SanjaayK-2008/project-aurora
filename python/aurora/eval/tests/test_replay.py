from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.data import CanonicalEvent, DataKind, EventType, SealedTestError, Side  # noqa: E402
from aurora.eval import ReplayConfig, run_replay_suite, simulate_replay  # noqa: E402


def ev(seq: int, ts: int, px: int, sz: int = 1000) -> CanonicalEvent:
    return CanonicalEvent(
        seq_id=seq, instrument_id="BTCUSDT-SYNTH", ts_event_ns=ts, ts_recv_ns=ts,
        event_type=EventType.TRADE, side=Side.BID, price_tick=px, size_lot=sz,
        order_id=0, flags=0, data_kind=DataKind.SYNTHETIC, source_id="s", license="CC0",
    )


def _trend_events(n: int = 30) -> list[CanonicalEvent]:
    return [ev(i, 1_000_000_000 * i, 5_000_000 + 100 * i, 500) for i in range(1, n + 1)]


def test_zero_signal_cost_sanity_and_accounting() -> None:
    res = simulate_replay(_trend_events(), ReplayConfig(strategy="zero", decision_interval_ns=2_000_000_000))
    assert len(res.fills) == 0
    assert res.total_fees == 0.0 and res.total_slippage == 0.0 and res.total_impact == 0.0
    assert res.accounting_residual < 1e-8
    assert res.net_pnl == pytest.approx(res.equity)


def test_momentum_replay_fills_and_reconciliation() -> None:
    res = simulate_replay(
        _trend_events(),
        ReplayConfig(strategy="momentum", decision_interval_ns=2_000_000_000,
                     signal_lookback_ns=3_000_000_000, signal_threshold_bps=0.01,
                     max_position_lots=2.0, lot_size=1.0, latency_ns=0),
    )
    assert len(res.fills) > 0
    assert res.final_position_lots != 0.0
    assert res.accounting_residual < 1e-6
    assert res.total_fees >= 0.0 and res.total_slippage >= 0.0 and res.total_impact >= 0.0


def test_determinism_latency_and_queue_bounds() -> None:
    cfg = ReplayConfig(strategy="momentum", decision_interval_ns=2_000_000_000,
                       signal_lookback_ns=3_000_000_000, signal_threshold_bps=0.01,
                       max_position_lots=2.0, lot_size=1.0)
    a = simulate_replay(_trend_events(), cfg)
    b = simulate_replay(_trend_events(), cfg)
    assert a.result_hash() == b.result_hash()
    slow = simulate_replay(_trend_events(), ReplayConfig(**{**cfg.__dict__, "latency_ns": 10**15}))
    assert len(slow.fills) == 0
    opt = simulate_replay(_trend_events(), ReplayConfig(**{**cfg.__dict__, "queue_mode": "optimistic"}))
    pes = simulate_replay(_trend_events(), ReplayConfig(**{**cfg.__dict__, "queue_mode": "pessimistic"}))
    assert opt.result_hash() != pes.result_hash() or opt.fills == pes.fills


def test_future_events_do_not_change_earlier_fills() -> None:
    base = _trend_events(20)
    future_ts = 1_000_000_000 * 100
    full = base + [ev(999, future_ts, 9_999_999, 10)]
    cfg = ReplayConfig(strategy="momentum", decision_interval_ns=2_000_000_000,
                       signal_lookback_ns=3_000_000_000, signal_threshold_bps=0.01,
                       max_position_lots=1.0, lot_size=1.0)
    r_base = simulate_replay(base, cfg)
    r_full = simulate_replay(full, cfg)
    early_base = [f for f in r_base.fills if f.ts_recv_ns < future_ts]
    early_full = [f for f in r_full.fills if f.ts_recv_ns < future_ts]
    assert early_base == early_full


def test_replay_suite_manifest_and_sealed_guard() -> None:
    results, manifest = run_replay_suite(_trend_events(), ReplayConfig(), run_id="suite_test", seed=1)
    assert len(results) == 8
    assert manifest.sealed_test is False
    assert manifest.metrics_summary
    with pytest.raises(SealedTestError):
        run_replay_suite(_trend_events(), ReplayConfig(), allow_sealed_test=True, final_evaluation=False)


def test_partial_fills_keep_absolute_target_and_costs_reconcile() -> None:
    events = [ev(i, i * 1_000_000_000, px, 1)
              for i, px in enumerate([10000, 10100, 10200, 10300, 10400, 10500], 1)]
    cfg = ReplayConfig(strategy="momentum", lot_size=0.25, max_position_lots=3,
                       decision_interval_ns=10_000_000_000, signal_threshold_bps=1)
    # Trigger one target and allow subsequent events to complete it.
    cfg = ReplayConfig(**{**cfg.__dict__, "decision_interval_ns": 1_000_000_000})
    result = simulate_replay(events, cfg)
    assert result.final_position_lots == pytest.approx(3)
    assert result.equity == pytest.approx(result.final_cash + 3 * 0.25 * result.final_mark)
    assert result.net_pnl == pytest.approx(result.gross_pnl - result.total_fees
                                           - result.total_slippage - result.total_impact
                                           - result.total_financing)
    assert sum(f.slippage for f in result.fills) == pytest.approx(result.total_slippage)


def test_experiment_store_roundtrip(tmp_path: Path) -> None:
    from aurora.experiments import ExperimentStore

    results, manifest = run_replay_suite(_trend_events(), ReplayConfig(), run_id="persist")
    store = ExperimentStore(tmp_path / "research.sqlite")
    store.save(manifest, results)
    loaded = ExperimentStore(tmp_path / "research.sqlite").load("persist")
    assert loaded is not None
    assert loaded["manifest"]["data_hash"] == manifest.data_hash
    assert loaded["results"]["zero_optimistic_cost1"]["config"]["lot_size"] == 0.001
    assert store.load("missing") is None
