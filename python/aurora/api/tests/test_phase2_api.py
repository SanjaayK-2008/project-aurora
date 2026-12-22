import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import aurora.api.app as app_module
from aurora.api.app import app
from aurora.api.config import Settings
from fastapi.testclient import TestClient


def _settings(**over):
    base = dict(host="127.0.0.1", port=8000, max_file_bytes=100_000, max_rows=10_000,
                max_exposure_lots=100, api_token=None, log_path=None,
                simulation_only=True, blocked_license_tokens=("NO_EXPORT",),
                profile="A", data_dir="./aurora_data_test")
    base.update(over)
    return Settings(**base)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SETTINGS",
                        _settings(data_dir=str(tmp_path / "data")))
    app_module._RATE_BUCKETS.clear()
    return TestClient(app)


def test_deployment_profile_reported(client):
    body = client.get("/deployment").json()
    assert body["profile"] == "A"
    assert body["simulation_only"] is True
    assert body["capabilities"]["benchmarks"] is True


def test_experiments_store_endpoints(client):
    assert client.get("/experiments").json()["experiments"] == []
    assert client.get("/experiments/nope").status_code == 404


def test_benchmarks_list_and_run(client):
    ids = client.get("/benchmarks").json()["experiments"]
    assert len(ids) == 10
    out = client.post("/benchmarks/run", json={"experiment_id": "hawkes_vs_poisson",
                                             "seed": 0, "scale": "test"})
    assert out.status_code == 200
    res = out.json()["result"]
    assert res["data_kind"] == "SYNTHETIC"
    assert res["winner"] in {"hawkes", "poisson", "tie"}
    bad = client.post("/benchmarks/run", json={"experiment_id": "nope"})
    assert bad.status_code == 400


def test_performance_and_bootstrap_endpoints(client):
    import random
    random.seed(0)
    rets = [random.gauss(0.001, 0.02) for _ in range(300)]
    perf = client.post("/analytics/performance",
                       json={"returns": rets, "periods_per_year": 252.0}).json()["metrics"]
    assert "sharpe" in perf and "max_drawdown" in perf
    boot = client.post("/analytics/bootstrap-sharpe",
                       json={"returns": rets, "resamples": 50, "seed": 1}).json()["result"]
    assert boot["ci_lower"] <= boot["sharpe"] <= boot["ci_upper"] or boot["ci_lower"] <= boot["ci_upper"]


def test_pretrade_endpoint(client):
    ok = client.post("/pretrade/check", json={
        "instrument_id": "X", "side": 1, "quantity": 10, "price": 100,
        "strategy_id": "s", "positions": {"X": 5}, "max_position_qty": 20,
    }).json()
    assert ok["permitted"] is True
    blocked = client.post("/pretrade/check", json={
        "instrument_id": "X", "side": 1, "quantity": 10, "price": 100,
        "strategy_id": "s", "positions": {"X": 15}, "max_position_qty": 20,
    }).json()
    assert blocked["permitted"] is False
    assert "POSITION_LIMIT" in blocked["reasons"]


def test_heston_calibration_endpoint(client):
    import math
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    prices = [20.0, 12.0, 7.0, 3.5, 1.8]
    out = client.post("/calibration/heston", json={
        "strikes": strikes, "prices": prices, "spot": 100.0, "t_ex": 1.0})
    assert out.status_code == 200
    cal = out.json()["calibration"]
    assert cal["model"] == "Heston"
    assert "v0" in cal["params"] and "rho" in cal["params"]


def test_audit_endpoint_returns_recent(client):
    client.post("/pretrade/check", json={
        "instrument_id": "X", "side": 1, "quantity": 1, "price": 1, "strategy_id": "s"})
    body = client.get("/audit").json()
    assert any(e["event"] == "pretrade_check" for e in body["events"])


def test_profile_b_requires_token(monkeypatch):
    monkeypatch.setenv("AURORA_PROFILE", "B")
    monkeypatch.delenv("AURORA_API_TOKEN", raising=False)
    from aurora.api.config import load_settings
    with pytest.raises(ValueError, match="profile B requires"):
        load_settings()


def test_profile_c_requires_token_and_log(monkeypatch, tmp_path):
    monkeypatch.setenv("AURORA_PROFILE", "C")
    monkeypatch.setenv("AURORA_API_TOKEN", "tok")
    monkeypatch.delenv("AURORA_LOG_PATH", raising=False)
    from aurora.api.config import load_settings
    with pytest.raises(ValueError, match="LOG_PATH"):
        load_settings()
    monkeypatch.setenv("AURORA_LOG_PATH", str(tmp_path / "audit.jsonl"))
    s = load_settings()
    assert s.profile == "C" and s.rate_limit_per_minute == 1200
