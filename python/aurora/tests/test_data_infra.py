"""Targeted verification tests for Phase 04 canonical data & event infrastructure."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from aurora.data import (  # noqa: E402
    CanonicalEvent,
    DataKind,
    EventType,
    RejectReason,
    SealedTestError,
    Side,
    as_of_join,
    load_instruments_jsonl,
    make_chronological_splits,
    normalize_stream_to_events,
    slice_split,
)


def _instruments():
    return load_instruments_jsonl(ROOT / "fixtures" / "synthetic_instruments_v1.jsonl")


def test_quarantine_reason_counts() -> None:
    raw_path = ROOT / "fixtures" / "synthetic_raw_v1.jsonl"
    res = normalize_stream_to_events(raw_path, _instruments())
    assert res.reason_counts[RejectReason.DUPLICATE_SEQ_ID.value] == 1
    assert res.reason_counts[RejectReason.OUT_OF_ORDER_TS.value] == 1
    assert res.reason_counts[RejectReason.SEQ_GAP.value] == 1
    assert res.reason_counts[RejectReason.CROSSED_BOOK.value] == 1
    assert res.reason_counts[RejectReason.MALFORMED_ROW.value] == 1
    assert res.reason_counts[RejectReason.MISSING_ORDER_ID.value] == 1
    # Note: seq 10->11 was accepted? Wait let's verify exact counts from fixture!
    assert sum(res.reason_counts.values()) == len(res.quarantine)


def test_round_trip_canonical_jsonl(tmp_path: Path) -> None:
    raw_path = ROOT / "fixtures" / "synthetic_raw_v1.jsonl"
    res = normalize_stream_to_events(raw_path, _instruments(), cache_dir=tmp_path)
    lines = res.canonical_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(res.events)
    for line, ev in zip(lines, res.events):
        parsed = json.loads(line)
        assert parsed == ev.to_dict()


def test_deterministic_ordering() -> None:
    raw_path = ROOT / "fixtures" / "synthetic_raw_v1.jsonl"
    res = normalize_stream_to_events(raw_path, _instruments())
    keys = [e.order_key() for e in res.events]
    assert keys == sorted(keys)


def test_as_of_join_blocks_future_data() -> None:
    e1 = CanonicalEvent(
        seq_id=1, instrument_id="BTCUSDT-SYNTH", ts_event_ns=100, ts_recv_ns=110,
        event_type=EventType.TRADE, side=Side.BID, price_tick=100, size_lot=1,
        order_id=0, flags=0, data_kind=DataKind.SYNTHETIC, source_id="s", license="CC0",
    )
    e_future = CanonicalEvent(
        seq_id=2, instrument_id="BTCUSDT-SYNTH", ts_event_ns=150, ts_recv_ns=200,
        event_type=EventType.TRADE, side=Side.ASK, price_tick=999, size_lot=1,
        order_id=0, flags=0, data_kind=DataKind.SYNTHETIC, source_id="s", license="CC0",
    )
    joined = as_of_join([100, 150, 200], [e_future, e1], instrument_id="BTCUSDT-SYNTH")
    # At t=100 nothing received yet; at t=150 only e1 (ts_recv_ns=110 <= 150); at t=200 e_future visible.
    assert joined[0] is None
    assert joined[1] == e1
    assert joined[2] == e_future
    for t, ev in zip([100, 150, 200], joined):
        assert ev is None or ev.ts_recv_ns <= t


def test_chronological_splits_purge_embargo_and_sealed_test() -> None:
    bounds = make_chronological_splits(start_ns=0, end_ns=10_000, label_horizon_ns=500, train_frac=0.6, val_frac=0.2)
    assert bounds.train_end_ns == 5_500
    assert bounds.val_start_ns == 6_500
    assert bounds.val_end_ns == 7_500
    assert bounds.test_start_ns == 8_500

    events = [
        CanonicalEvent(
            seq_id=i, instrument_id="BTCUSDT-SYNTH", ts_event_ns=ts, ts_recv_ns=ts,
            event_type=EventType.TRADE, side=Side.BID, price_tick=100, size_lot=1,
            order_id=0, flags=0, data_kind=DataKind.SYNTHETIC, source_id="s", license="CC0",
        )
        for i, ts in enumerate([1000, 6000, 7000, 8000, 9000], start=1)
    ]

    train = slice_split(events, bounds, "train")
    val = slice_split(events, bounds, "val")
    assert [e.ts_recv_ns for e in train] == [1000]
    assert [e.ts_recv_ns for e in val] == [7000]
    # 6000 and 8000 sit inside purge/embargo gaps and must not leak!

    with pytest.raises(SealedTestError):
        slice_split(events, bounds, "test")

    test_events = slice_split(events, bounds, "test", allow_sealed_test=True)
    assert [e.ts_recv_ns for e in test_events] == [9000]
