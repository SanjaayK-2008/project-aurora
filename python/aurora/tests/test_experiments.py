from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aurora.experiments import ExperimentStore  # noqa: E402


def _events():
    from aurora.data import CanonicalEvent, DataKind, EventType, Side
    return [
        CanonicalEvent(seq_id=i, instrument_id="BTCUSDT-SYNTH", ts_event_ns=i * 10**9,
                       ts_recv_ns=i * 10**9, event_type=EventType.TRADE,
                       side=Side.BID, price_tick=100, size_lot=1, order_id=0,
                       flags=0, data_kind=DataKind.SYNTHETIC,
                       source_id="t", license="CC0")
        for i in range(1, 30)
    ]


def test_store_list_compare_versions(tmp_path: Path) -> None:
    from aurora.eval.replay import ReplayConfig, run_replay_suite

    events = _events()
    store = ExperimentStore(tmp_path / "r.sqlite")
    res1, man1 = run_replay_suite(events, ReplayConfig(), run_id="run_a")
    store.save(man1, res1)
    res2, man2 = run_replay_suite(events, ReplayConfig(cost_multiplier=2.0), run_id="run_b")
    store.save(man2, res2)

    listing = store.list()
    assert {r["run_id"] for r in listing} == {"run_a", "run_b"}
    assert all("data_hash" in r and "theta_id" in r for r in listing)

    cmp = store.compare("run_a", "run_b")
    assert cmp["run_a"] == "run_a" and cmp["run_b"] == "run_b"
    assert isinstance(cmp["manifest_differences"], dict)
    assert isinstance(cmp["metric_deltas_b_minus_a"], dict)
    json.dumps(cmp)

    vers = store.versions(man1.theta_id)
    assert len(vers) >= 1
    assert {v["run_id"] for v in vers} <= {"run_a", "run_b"}

    with pytest.raises(KeyError):
        store.compare("run_a", "missing")


def test_store_empty_list(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "empty.sqlite")
    assert store.list() == []
    assert store.versions("none") == []
