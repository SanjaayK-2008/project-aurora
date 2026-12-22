from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from fastapi.testclient import TestClient  # noqa: E402

from aurora.api.app import app  # noqa: E402
from aurora.data import CanonicalEvent, DataKind, EventType, Side  # noqa: E402

client = TestClient(app)


def _events_file(tmp_path: Path) -> Path:
    events = [
        CanonicalEvent(
            seq_id=i, instrument_id="BTCUSDT-SYNTH", ts_event_ns=i * 10**9, ts_recv_ns=i * 10**9,
            event_type=EventType.TRADE, side=Side.BID, price_tick=5_000_000 + i * 10,
            size_lot=100, order_id=0, flags=0, data_kind=DataKind.SYNTHETIC,
            source_id="api_test", license="CC0",
        )
        for i in range(1, 40)
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(e.to_dict(), sort_keys=True) for e in events) + "\n", encoding="utf-8")
    return path


def test_health_state_and_data_validation(tmp_path: Path) -> None:
    assert client.get("/health").json()["status"] == "ok"
    state = client.get("/state").json()
    assert state["schema_version"] == "aurora.api.v1"
    assert "phase" in state
    path = _events_file(tmp_path)
    out = client.post("/data/validate", json={"path": str(path)})
    assert out.status_code == 200
    assert out.json()["validation"]["n_events"] == 39
    bad = client.post("/data/validate", json={"path": str(tmp_path / "missing.jsonl")})
    assert bad.status_code == 422


def test_pilot_workflow_and_experiment_export(tmp_path: Path) -> None:
    path = _events_file(tmp_path)
    pilot = client.post("/pilot/run", json={"path": str(path), "strategy": "momentum", "seed": 7})
    assert pilot.status_code == 200
    body = pilot.json()
    assert body["replay"]["result_hash"]
    assert "net_pnl" in body["export_csv"]
    exp = client.post("/experiments", json={"path": str(path), "strategy": "zero", "seed": 7})
    assert exp.status_code == 200
    task_id = exp.json()["task"]["task_id"]
    task = client.get(f"/tasks/{task_id}").json()["task"]
    assert task["status"] == "COMPLETED"
    csv_resp = client.get(f"/tasks/{task_id}/export", params={"format": "csv"})
    assert csv_resp.status_code == 200 and "net_pnl" in csv_resp.text


def test_domain_endpoints_contracts() -> None:
    val = client.post("/valuation/assess", json={"payload": {
        "q_measure": "Q", "q_value": 100.0, "q_std": 0.5,
        "p_measure": "P", "p_value": 101.0, "p_std": 0.5,
        "bid": 99.0, "ask": 101.0, "unit": "USD", "cost_bps": 5.0, "model_error": 0.2,
    }})
    assert val.status_code == 200
    assert val.json()["assessment"]["q_price"]["measure"] == "Q"
    bad = client.post("/valuation/assess", json={"payload": {
        "q_measure": "P", "q_value": 100.0, "p_measure": "P", "p_value": 101.0,
        "bid": 99.0, "ask": 101.0,
    }})
    assert bad.status_code == 400
    dec = client.post("/decisions/simulate", json={"payload": {
        "ts_asof_ns": 1, "decision_id": "d", "instrument_id": "X", "inventory": 10.0,
        "horizon": 4, "fee_bps": 1.0, "half_spread_bps": 2.0, "temporary_impact": 0.01,
        "permanent_impact": 0.001, "sigma": 1.0, "unit_notional": 100.0, "risk_lambda": 0.001,
    }})
    assert dec.status_code == 200 and dec.json()["decision"]["feasible"] is True
    risk = client.post("/risk/evaluate", json={"payload": {
        "ts_asof_ns": 1, "decision_id": "d", "returns": [0.01, -0.02] * 50,
        "gross_notional": 1000.0, "net_delta": 0.0, "net_vega": 0.0, "drawdown_pct": 1.0,
        "max_gross_notional": 100.0,
    }})
    assert risk.status_code == 200
    assert risk.json()["risk_report"]["approved"] is False
    assert risk.json()["limit_action"] == "BLOCK"
