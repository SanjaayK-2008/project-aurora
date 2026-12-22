from __future__ import annotations

from dataclasses import asdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .audit import audit
from .config import SETTINGS
from aurora.data.schemas import CanonicalEvent, DataKind, EventType, Side
from aurora.eval import (
    ControlDecision,
    CostModel,
    MarketQuote,
    ReplayConfig,
    ReplayResult,
    RiskLimits,
    RiskReport,
    TypedQuantity,
    UnifiedAssessment,
    cvar_optimize_weights,
    evaluate_limits,
    joint_mpc_decision,
    limit_action,
    simulate_replay,
    unified_assessment,
)

SCHEMA_VERSION = "aurora.api.v1"
MAX_FILE_BYTES = 50_000_000
MAX_ROWS = 200_000

_REQUIRED_EVENT_FIELDS = {
    "seq_id", "instrument_id", "ts_event_ns", "ts_recv_ns", "event_type", "side",
    "price_tick", "size_lot", "order_id", "flags", "data_kind", "source_id",
}


class DataValidationError(ValueError):
    """Raised for unsupported or invalid user data; messages never include local paths."""


def _parse_enum(enum_cls: type, value: Any, field: str) -> Any:
    try:
        return enum_cls(value)
    except Exception as exc:
        raise DataValidationError(f"invalid {field}: {value!r}") from exc


def event_from_dict(raw: dict[str, Any]) -> CanonicalEvent:
    missing = _REQUIRED_EVENT_FIELDS - set(raw)
    if missing:
        raise DataValidationError(f"missing required fields: {sorted(missing)}")
    try:
        return CanonicalEvent(
            seq_id=int(raw["seq_id"]),
            instrument_id=str(raw["instrument_id"]),
            ts_event_ns=int(raw["ts_event_ns"]),
            ts_recv_ns=int(raw["ts_recv_ns"]),
            event_type=_parse_enum(EventType, raw["event_type"], "event_type"),
            side=_parse_enum(Side, int(raw["side"]), "side"),
            price_tick=int(raw["price_tick"]),
            size_lot=int(raw["size_lot"]),
            order_id=int(raw["order_id"]),
            flags=int(raw["flags"]),
            data_kind=_parse_enum(DataKind, raw["data_kind"], "data_kind"),
            source_id=str(raw["source_id"]),
            license=str(raw.get("license", "UNKNOWN")),
            schema_version=str(raw.get("schema_version", "1.0")),
            ingest_batch_id=str(raw.get("ingest_batch_id", "api")),
            ask_price_tick=int(raw.get("ask_price_tick", 0)),
            ask_size_lot=int(raw.get("ask_size_lot", 0)),
            underlying_price_tick=int(raw.get("underlying_price_tick", 0)),
            implied_vol=float(raw.get("implied_vol", 0.0)),
            delta=float(raw.get("delta", 0.0)),
        )
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"malformed event row: {exc}") from exc


def load_canonical_events(path: str | Path, max_bytes: int | None = None, max_rows: int | None = None) -> list[CanonicalEvent]:
    """Load AURORA canonical event JSONL with size/schema/path validation."""
    max_bytes = SETTINGS.max_file_bytes if max_bytes is None else max_bytes
    max_rows = SETTINGS.max_rows if max_rows is None else max_rows
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise DataValidationError("data file not found")
    if p.suffix.lower() != ".jsonl":
        raise DataValidationError("unsupported data format: expected .jsonl canonical events")
    size = p.stat().st_size
    if size > max_bytes:
        raise DataValidationError(f"data file exceeds size limit ({max_bytes} bytes)")
    events: list[CanonicalEvent] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if line_no > max_rows:
                raise DataValidationError(f"data file exceeds row limit ({max_rows})")
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataValidationError(f"malformed JSON at row {line_no}") from exc
            if not isinstance(raw, dict):
                raise DataValidationError(f"row {line_no} is not a JSON object")
            events.append(event_from_dict(raw))
    if not events:
        raise DataValidationError("data file contains no events")
    return events


def assert_export_license_allowed(events: Sequence[CanonicalEvent]) -> None:
    """Block export/replay of data whose licence forbids redistribution or export."""
    for e in events:
        lic = (e.license or "").upper()
        for token in SETTINGS.blocked_license_tokens:
            if token in lic:
                raise DataValidationError("data licence forbids export")


def data_validation_report(events: Sequence[CanonicalEvent]) -> dict[str, Any]:
    kinds = sorted({e.data_kind.value for e in events})
    instruments = sorted({e.instrument_id for e in events})
    ts = [e.ts_recv_ns for e in events if e.ts_recv_ns > 0]
    return {
        "schema_version": SCHEMA_VERSION,
        "n_events": len(events),
        "n_instruments": len(instruments),
        "instruments": instruments[:20],
        "data_kinds": kinds,
        "min_ts_recv_ns": min(ts) if ts else None,
        "max_ts_recv_ns": max(ts) if ts else None,
        "synthetic_label": "SYNTHETIC" if kinds == ["SYNTHETIC"] else "MIXED_OR_REAL",
    }


def _dominant_instrument(events: Sequence[CanonicalEvent]) -> tuple[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        counts[e.instrument_id] = counts.get(e.instrument_id, 0) + 1
    inst, n = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return inst, n


def metrics_csv(metrics: dict[str, float]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["metric", "value"])
    for k in sorted(metrics):
        writer.writerow([k, f"{metrics[k]:.12g}"])
    return out.getvalue()


def run_pilot_workflow(
    data_path: str | Path,
    strategy: str = "momentum",
    queue_mode: str = "optimistic",
    cost_multiplier: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Buyer workflow: user data file -> validation -> deterministic replay -> exportable result."""
    events = load_canonical_events(data_path)
    assert_export_license_allowed(events)
    audit("pilot_workflow_start", n_events=len(events))
    inst, n_inst = _dominant_instrument(events)
    filtered = [e for e in events if e.instrument_id == inst]
    cfg = ReplayConfig(
        strategy=strategy, instrument_id=inst, queue_mode=queue_mode,
        cost_multiplier=cost_multiplier, seed=seed,
        data_kind="SYNTHETIC" if all(e.data_kind == DataKind.SYNTHETIC for e in filtered) else "REAL",
    )
    result = simulate_replay(filtered, cfg, manifest_id=f"pilot_{seed}")
    metrics = result.metrics()
    audit("pilot_workflow_complete", result_hash=result.result_hash(), net_pnl=metrics["net_pnl"])
    return {
        "schema_version": SCHEMA_VERSION,
        "validation": data_validation_report(events),
        "instrument_id": inst,
        "events_used": len(filtered),
        "events_excluded_other_instruments": len(events) - len(filtered),
        "replay": {
            "manifest_id": result.manifest_id,
            "result_hash": result.result_hash(),
            "metrics": metrics,
            "n_fills": len(result.fills),
            "final_position_lots": result.final_position_lots,
            "final_mark": result.final_mark,
            "accounting_residual": result.accounting_residual,
        },
        "export_csv": metrics_csv(metrics),
    }


def _task_store_path() -> Path:
    return Path(os.environ.get("AURORA_TASK_STORE", Path(tempfile.gettempdir()) / "aurora_tasks.json"))


def _task_store() -> dict[str, Any]:
    path = _task_store_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _task_store_save(tasks: dict[str, Any]) -> None:
    path = _task_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(tasks, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def submit_replay_task(events: Sequence[CanonicalEvent], cfg: ReplayConfig) -> dict[str, Any]:
    payload = json.dumps({"events": [e.to_dict() for e in events], "cfg": asdict(cfg)}, sort_keys=True, default=str)
    task_id = "task_" + hashlib.sha256(payload.encode()).hexdigest()[:16]
    tasks = _task_store()
    if task_id not in tasks:
        tasks[task_id] = {"task_id": task_id, "status": "RUNNING", "schema_version": SCHEMA_VERSION}
        _task_store_save(tasks)
        try:
            result = simulate_replay(events, cfg, manifest_id=task_id)
            tasks[task_id].update({"status": "COMPLETED", "result": result.to_dict()})
        except Exception as exc:
            tasks[task_id].update({"status": "FAILED", "error": str(exc)})
        _task_store_save(tasks)
    return tasks[task_id]


def submit_file_replay_task(data_path: str | Path, strategy: str = "zero", queue_mode: str = "optimistic", seed: int = 0) -> dict[str, Any]:
    events = load_canonical_events(data_path)
    assert_export_license_allowed(events)
    audit("experiment_task_start", n_events=len(events), strategy=strategy)
    inst, _ = _dominant_instrument(events)
    filtered = [e for e in events if e.instrument_id == inst]
    cfg = ReplayConfig(strategy=strategy, instrument_id=inst, queue_mode=queue_mode, seed=seed,
                       data_kind="SYNTHETIC" if all(e.data_kind == DataKind.SYNTHETIC for e in filtered) else "REAL")
    return submit_replay_task(filtered, cfg)


def get_task(task_id: str) -> dict[str, Any] | None:
    return _task_store().get(task_id)


def assess_valuation(payload: dict[str, Any]) -> dict[str, Any]:
    q = TypedQuantity(payload["q_measure"], float(payload["q_value"]), float(payload.get("q_std", 0.0)), str(payload.get("unit", "USD")), str(payload.get("data_kind", "SYNTHETIC")))
    p = TypedQuantity(payload["p_measure"], float(payload["p_value"]), float(payload.get("p_std", 0.0)), str(payload.get("unit", "USD")), str(payload.get("data_kind", "SYNTHETIC")))
    quote = MarketQuote(float(payload["bid"]), float(payload["ask"]), str(payload.get("data_kind", "SYNTHETIC")))
    out = unified_assessment(
        str(payload.get("instrument_id", "UNKNOWN")), int(payload.get("ts_asof_ns", 0)), q, p, quote,
        float(payload.get("cost_bps", 0.0)), float(payload.get("model_error", 0.0)),
        str(payload.get("theta_id", "api")), str(payload.get("model_version", "api_v1")),
    )
    return {"schema_version": SCHEMA_VERSION, "assessment": out.to_dict()}


def simulate_decision(payload: dict[str, Any]) -> dict[str, Any]:
    model = CostModel(
        fee_bps=float(payload.get("fee_bps", 1.0)), half_spread_bps=float(payload.get("half_spread_bps", 2.0)),
        temporary_impact=float(payload.get("temporary_impact", 0.01)), permanent_impact=float(payload.get("permanent_impact", 0.001)),
        sigma=float(payload.get("sigma", 1.0)), unit_notional=float(payload.get("unit_notional", 100.0)),
        provenance=str(payload.get("provenance", "api_input")),
    )
    dec = joint_mpc_decision(
        int(payload.get("ts_asof_ns", 0)), str(payload.get("decision_id", "api_decision")),
        str(payload.get("instrument_id", "UNKNOWN")), float(payload["inventory"]), int(payload["horizon"]),
        model, float(payload.get("risk_lambda", 1e-3)), str(payload.get("state_version", "api_state")),
        max_trade=payload.get("max_trade"), data_kind=str(payload.get("data_kind", "SYNTHETIC")),
    )
    return {"schema_version": SCHEMA_VERSION, "decision": dec.to_dict()}


def engine_state() -> dict[str, Any]:
    """Return public engine state without local filesystem paths."""
    state_path = Path(__file__).resolve().parents[3] / "aurora_state.json"
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataValidationError("engine state unavailable") from exc
    return {
        "schema_version": SCHEMA_VERSION,
        "project": data.get("project"),
        "phase": data.get("phase"),
        "phase_name": data.get("phase_name"),
        "status": data.get("status"),
        "last_handoff": data.get("last_handoff"),
        "buyer_focus": data.get("buyer_focus"),
    }


def evaluate_risk(payload: dict[str, Any]) -> dict[str, Any]:
    limits = RiskLimits(
        max_var=float(payload.get("max_var", math.inf)), max_cvar=float(payload.get("max_cvar", math.inf)),
        max_drawdown_pct=float(payload.get("max_drawdown_pct", math.inf)), max_gross_notional=float(payload.get("max_gross_notional", math.inf)),
        max_abs_net_delta=float(payload.get("max_abs_net_delta", math.inf)), max_stale_sources=int(payload.get("max_stale_sources", 0)),
        provenance=str(payload.get("provenance", "api_input")),
    )
    report = evaluate_limits(
        int(payload.get("ts_asof_ns", 0)), str(payload.get("decision_id", "api_decision")),
        payload["returns"], float(payload["gross_notional"]), float(payload.get("net_delta", 0.0)),
        float(payload.get("net_vega", 0.0)), float(payload.get("drawdown_pct", 0.0)),
        payload.get("stale_sources", []), limits, scenario=str(payload.get("scenario", "historical")),
        data_kind=str(payload.get("data_kind", "SYNTHETIC")), model_version=str(payload.get("model_version", "api_v1")),
    )
    return {"schema_version": SCHEMA_VERSION, "risk_report": report.to_dict(), "limit_action": limit_action(report)}
