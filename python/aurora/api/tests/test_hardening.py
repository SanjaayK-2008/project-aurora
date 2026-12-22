import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import aurora.api.app as app_module
import aurora.api.audit as audit_module
from aurora.api import service
from aurora.api.app import app
from aurora.api.config import Settings, load_settings
from aurora.data.schemas import CanonicalEvent, DataKind, EventType, Side
from fastapi.testclient import TestClient


def _events(n=100, license="CC0"):
    return [CanonicalEvent(
        seq_id=i, instrument_id="SYNTH", ts_event_ns=1_000_000_000 + i * 1_000_000_000,
        ts_recv_ns=1_000_000_000 + i * 1_000_000_000, event_type=EventType.TRADE,
        side=Side.BID, price_tick=5_000_000 + i * 10, size_lot=100, order_id=0, flags=0,
        data_kind=DataKind.SYNTHETIC, source_id="hardening_test", license=license,
    ) for i in range(n)]


def _settings(**over):
    base = dict(host="127.0.0.1", port=8000, max_file_bytes=1000, max_rows=10,
                max_exposure_lots=5, api_token=None, log_path=None,
                simulation_only=True, blocked_license_tokens=("NO_EXPORT",))
    base.update(over)
    return Settings(**base)


def test_remote_host_requires_token(monkeypatch):
    monkeypatch.setenv("AURORA_HOST", "0.0.0.0")
    monkeypatch.delenv("AURORA_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="requires AURORA_API_TOKEN"):
        load_settings()


def test_remote_host_with_token_loads(monkeypatch):
    monkeypatch.setenv("AURORA_HOST", "0.0.0.0")
    monkeypatch.setenv("AURORA_API_TOKEN", "tok")
    assert load_settings().remote_requires_token is True


def test_bad_port_rejected(monkeypatch):
    monkeypatch.setenv("AURORA_PORT", "70000")
    with pytest.raises(ValueError, match="AURORA_PORT"):
        load_settings()


def test_simulation_only_cannot_be_disabled(monkeypatch):
    monkeypatch.setenv("AURORA_SIMULATION_ONLY", "0")
    with pytest.raises(ValueError, match="SIMULATION_ONLY"):
        load_settings()


def test_blocked_license_rejected(tmp_path):
    path = tmp_path / "restricted.jsonl"
    path.write_text("\n".join(json.dumps(e.to_dict()) for e in _events(license="NO_EXPORT licensed")), encoding="utf-8")
    with pytest.raises(service.DataValidationError):
        service.run_pilot_workflow(path)


def test_audit_log_written_to_configured_path(tmp_path, monkeypatch):
    log = tmp_path / "audit.jsonl"
    monkeypatch.setattr(audit_module, "SETTINGS", _settings(log_path=str(log)))
    audit_module.audit("unit_test_event", marker=1)
    assert log.exists()
    rec = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["event"] == "unit_test_event" and rec["marker"] == 1


def test_remote_auth_required_when_enabled(monkeypatch):
    monkeypatch.setattr(app_module, "SETTINGS", _settings(host="0.0.0.0", api_token="secret-token"))
    client = TestClient(app)
    assert client.get("/state").status_code == 401
    assert client.get("/state", headers={"Authorization": "Bearer secret-token"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_ready_reports_limits():
    body = TestClient(app).get("/ready").json()
    assert body["status"] == "ready"
    assert body["simulation_only"] is True
    assert body["limits"]["max_rows"] > 0
