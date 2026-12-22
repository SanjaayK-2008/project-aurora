"""AURORA end-to-end smoke test (created in Phase 04; later phases extend stages)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from aurora.data import (  # noqa: E402
    DataKind,
    Forecast,
    build_manifest,
    load_instruments_jsonl,
    make_chronological_splits,
    normalize_stream_to_events,
    write_manifest,
)
from aurora.eval import (  # noqa: E402
    CostModel,
    MarketQuote,
    ReplayConfig,
    RiskLimits,
    TypedQuantity,
    evaluate_limits,
    limit_action,
    portfolio_assessment,
    joint_mpc_decision,
    simulate_replay,
    publish_gaussian_forecast,
    unified_assessment,
)


def test_smoke_raw_fixture_to_canonical_and_manifest(tmp_path: Path) -> None:
    inst_path = ROOT / "fixtures" / "synthetic_instruments_v1.jsonl"
    raw_path = ROOT / "fixtures" / "synthetic_raw_v1.jsonl"
    instruments = load_instruments_jsonl(inst_path)

    cache1 = tmp_path / "cache1"
    cache2 = tmp_path / "cache2"

    r1 = normalize_stream_to_events(raw_path, instruments, cache_dir=cache1)
    r2 = normalize_stream_to_events(raw_path, instruments, cache_dir=cache2)

    assert len(r1.events) == 11
    assert len(r1.quarantine) == 6
    assert r1.gap_count == 2
    assert all(e.data_kind == DataKind.SYNTHETIC for e in r1.events)
    assert all(e.source_id == "aurora_synth_v1" for e in r1.events)

    # Byte-identical canonical output for identical input
    assert r1.canonical_path is not None and r2.canonical_path is not None
    assert r1.canonical_path.read_bytes() == r2.canonical_path.read_bytes()

    # Hash-keyed cache hit on second run against same cache dir
    r1_cached = normalize_stream_to_events(raw_path, instruments, cache_dir=cache1)
    assert r1_cached.cache_hit is True
    assert len(r1_cached.events) == len(r1.events)

    # Chronological split + manifest
    bounds = make_chronological_splits(
        start_ns=min(e.ts_recv_ns for e in r1.events),
        end_ns=max(e.ts_recv_ns for e in r1.events),
        label_horizon_ns=100_000_000,
    )
    manifest = build_manifest(
        run_id="smoke_phase04",
        seed=42,
        theta_id="none",
        data_kind=DataKind.SYNTHETIC,
        source_ids=[e.source_id for e in r1.events],
        data_hash=r1.input_hash,
        bounds=bounds,
        sealed_test=True,
    )
    out = write_manifest(manifest, tmp_path / "manifest.json")
    assert out.exists()
    assert manifest.sealed_test is True

    # Phase 05 stage: authoritative C++17 MicroBook engine invariants & features
    mb_exe = tmp_path / "test_microbook.exe"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(ROOT / "core" / "tests" / "test_microbook.cpp"),
            "-o",
            str(mb_exe),
        ],
        check=True,
    )
    proc = subprocess.run([str(mb_exe)], check=True, capture_output=True, text=True)
    assert "MICROBOOK_PASS" in proc.stdout

    # Phase 06 stage: authoritative C++17 StochSim intensity, MLE & scenarios
    ss_exe = tmp_path / "test_stochsim.exe"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(ROOT / "core" / "tests" / "test_stochsim.cpp"),
            "-o",
            str(ss_exe),
        ],
        check=True,
    )
    proc_ss = subprocess.run([str(ss_exe)], check=True, capture_output=True, text=True)
    assert "STOCHSIM_PASS" in proc_ss.stdout

    # Phase 07 stage: authoritative C++17 OptionForge valuation & Greeks
    of_exe = tmp_path / "test_optionforge.exe"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(ROOT / "core" / "tests" / "test_optionforge.cpp"),
            "-o",
            str(of_exe),
        ],
        check=True,
    )
    proc_of = subprocess.run([str(of_exe)], check=True, capture_output=True, text=True)
    assert "OPTIONFORGE_PASS" in proc_of.stdout

    # Phase 08-10 stages: StatArb, UnifiedState, CrossDomain (links ON & OFF)
    for name, marker in (
        ("test_statarb", "STATARB_PASS"),
        ("test_unified_state", "UNIFIED_STATE_PASS"),
        ("test_cross_domain", "CROSS_DOMAIN_PASS"),
    ):
        exe = tmp_path / f"{name}.exe"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
             str(ROOT / "core" / "tests" / f"{name}.cpp"), "-o", str(exe)],
            check=True,
        )
        p = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert marker in p.stdout

    # Phase 11 stage: publish one valid P-measure Forecast with uncertainty for Phases 12-13
    forecast = publish_gaussian_forecast(
        ts_asof_ns=max(e.ts_recv_ns for e in r1.events),
        horizon_ns=100_000_000,
        instrument_id="BTCUSDT-SYNTH",
        mean=0.0,
        variance=0.04,
        theta_id="p11_gaussian_v1",
        data_kind=DataKind.SYNTHETIC,
    )
    assert isinstance(forecast, Forecast)
    assert forecast.measure == "P"
    assert forecast.valid is True
    assert forecast.interval_lower < forecast.expected_return < forecast.interval_upper

    # Phase 12 stage: unified Q/P assessment with abstention on uncertainty
    q_price = TypedQuantity("Q", 100.0, 0.5, "USD", DataKind.SYNTHETIC.value)
    p_payoff = TypedQuantity("P", 101.0, 0.5, "USD", DataKind.SYNTHETIC.value)
    assessment = unified_assessment(
        "BTCUSDT-SYNTH",
        forecast.ts_asof_ns,
        q_price,
        p_payoff,
        MarketQuote(99.0, 101.0, DataKind.SYNTHETIC.value),
        cost_bps=5.0,
        model_error=0.2,
        theta_id=forecast.theta_id,
        model_version="smoke_v1",
    )
    assert assessment.abstain is True
    assert assessment.data_kind == DataKind.SYNTHETIC.value
    assert portfolio_assessment([assessment])["abstain"] is True

    # Phase 13 stage: one feasible joint execution Decision with rationale and constraints
    decision = joint_mpc_decision(
        forecast.ts_asof_ns,
        "smoke_decision_p13",
        "BTCUSDT-SYNTH",
        inventory=10.0,
        horizon=4,
        model=CostModel(1.0, 2.0, 0.01, 0.001, 1.0, 100.0, "smoke_cost_v1"),
        risk_lambda=1e-3,
        state_version=forecast.theta_id,
        data_kind=DataKind.SYNTHETIC.value,
    )
    assert decision.feasible is True
    assert decision.action == "EXECUTE"
    assert decision.rationale and decision.binding_constraints
    assert abs(sum(decision.trades) - 10.0) < 1e-6

    # Phase 14 stage: RiskReport with a blocked gross-notional limit breach
    risk_report = evaluate_limits(
        decision.ts_asof_ns,
        decision.decision_id,
        [0.001 * ((i % 7) - 3) for i in range(200)],
        gross_notional=10.0 * 100.0,
        net_delta=0.0,
        net_vega=0.0,
        drawdown_pct=1.0,
        stale_sources=(),
        limits=RiskLimits(max_gross_notional=500.0, provenance="smoke_risk_v1"),
        data_kind=DataKind.SYNTHETIC.value,
        model_version="smoke_risk_v1",
    )
    assert risk_report.approved is False
    assert "GROSS_NOTIONAL_LIMIT" in risk_report.breach_codes
    assert limit_action(risk_report) == "BLOCK"

    # Phase 15 stage: deterministic chronological replay with accounting reconciliation
    replay = simulate_replay(r1.events, ReplayConfig(strategy="zero", data_kind=DataKind.SYNTHETIC.value))
    assert replay.accounting_residual < 1e-6
    assert replay.data_kind == DataKind.SYNTHETIC.value
    assert replay.result_hash()

    # Phase 17 stage: same replay capability exposed through the local API
    from fastapi.testclient import TestClient
    from aurora.api.app import app

    assert r1.canonical_path is not None
    api_resp = TestClient(app).post("/pilot/run", json={"path": str(r1.canonical_path), "strategy": "zero", "seed": 17})
    assert api_resp.status_code == 200
    assert api_resp.json()["replay"]["result_hash"]
