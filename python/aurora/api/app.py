from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import audit as audit_mod
from . import service
from .config import RELEASE_VERSION, SETTINGS

app = FastAPI(title="AURORA Engine API", version=service.SCHEMA_VERSION)

# Simple per-client sliding-window rate limiter (in-memory, per process).
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def remote_auth_middleware(request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    if SETTINGS.requires_token:
        auth = request.headers.get("authorization", "")
        if auth != f"Bearer {SETTINGS.api_token}":
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=401, content={"detail": "authentication required"})
    # Rate limit all API calls (profile-dependent budget).
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    bucket = _RATE_BUCKETS[client]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= SETTINGS.rate_limit_per_minute:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=429, content={"detail": "rate limit exceeded"})
    bucket.append(now)
    return await call_next(request)


class DataPathRequest(BaseModel):
    path: str = Field(min_length=1)


class PilotRequest(BaseModel):
    path: str = Field(min_length=1)
    strategy: str = "momentum"
    queue_mode: str = "optimistic"
    cost_multiplier: float = 1.0
    seed: int = 0


class ExperimentRequest(BaseModel):
    path: str = Field(min_length=1)
    strategy: str = "zero"
    queue_mode: str = "optimistic"
    seed: int = 0


class ValuationRequest(BaseModel):
    payload: dict[str, Any]


class DecisionRequest(BaseModel):
    payload: dict[str, Any]


class RiskRequest(BaseModel):
    payload: dict[str, Any]


class ReturnsRequest(BaseModel):
    returns: list[float] = Field(min_length=2, max_length=100_000)
    periods_per_year: float | None = None


class BootstrapRequest(BaseModel):
    returns: list[float] = Field(min_length=10, max_length=100_000)
    block_size: int = Field(default=5, ge=1, le=500)
    resamples: int = Field(default=500, ge=10, le=5000)
    confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    seed: int = 0


class BenchmarkRunRequest(BaseModel):
    experiment_id: str = Field(min_length=1)
    seed: int = 0
    scale: str = Field(default="test", pattern="^(test|full)$")


class PreTradeRequest(BaseModel):
    instrument_id: str = Field(min_length=1)
    side: int
    quantity: float = Field(gt=0)
    price: float = Field(gt=0)
    strategy_id: str = Field(min_length=1)
    ts_ns: int = 0
    data_kind: str = "SYNTHETIC"
    positions: dict[str, float] | None = None
    max_position_qty: float = float("inf")
    blocked_instruments: list[str] = Field(default_factory=list)
    require_data_kind: str | None = None


class HestonFitRequest(BaseModel):
    strikes: list[float] = Field(min_length=5, max_length=200)
    prices: list[float] = Field(min_length=5, max_length=200)
    spot: float = Field(gt=0)
    t_ex: float = Field(gt=0)
    r: float = 0.0


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except service.DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "schema_version": service.SCHEMA_VERSION, "release": RELEASE_VERSION}


@app.get("/ready")
def ready() -> dict[str, Any]:
    return {
        "status": "ready",
        "release": RELEASE_VERSION,
        "simulation_only": SETTINGS.simulation_only,
        "limits": {
            "max_file_bytes": SETTINGS.max_file_bytes,
            "max_rows": SETTINGS.max_rows,
            "max_exposure_lots": SETTINGS.max_exposure_lots,
            "blocked_license_tokens": list(SETTINGS.blocked_license_tokens),
        },
    }


@app.get("/state")
def state() -> dict[str, Any]:
    return _call(service.engine_state)


@app.post("/data/validate")
def data_validate(req: DataPathRequest) -> dict[str, Any]:
    events = _call(service.load_canonical_events, req.path)
    return {"schema_version": service.SCHEMA_VERSION, "validation": service.data_validation_report(events)}


@app.post("/pilot/run")
def pilot_run(req: PilotRequest) -> dict[str, Any]:
    return _call(service.run_pilot_workflow, req.path, req.strategy, req.queue_mode, req.cost_multiplier, req.seed)


@app.post("/experiments")
def experiments(req: ExperimentRequest) -> dict[str, Any]:
    task = _call(service.submit_file_replay_task, req.path, req.strategy, req.queue_mode, req.seed)
    return {"schema_version": service.SCHEMA_VERSION, "task": task}


@app.get("/tasks/{task_id}")
def task_status(task_id: str) -> dict[str, Any]:
    task = service.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="unknown task_id")
    return {"schema_version": service.SCHEMA_VERSION, "task": task}


@app.get("/tasks/{task_id}/export")
def task_export(task_id: str, format: str = "json") -> Any:
    task = service.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="unknown task_id")
    if task.get("status") != "COMPLETED":
        raise HTTPException(status_code=409, detail="task not completed")
    result = task["result"]
    if format == "csv":
        return PlainTextResponse(service.metrics_csv(result["metrics"] if "metrics" in result else _metrics_from_result(result)), media_type="text/csv")
    if format == "json":
        return {"schema_version": service.SCHEMA_VERSION, "task_id": task_id, "result": result}
    raise HTTPException(status_code=400, detail="format must be json or csv")


def _metrics_from_result(result: dict[str, Any]) -> dict[str, float]:
    return {k: float(result[k]) for k in ("net_pnl", "gross_pnl", "total_fees", "total_slippage", "total_impact", "total_financing", "max_drawdown_pct", "accounting_residual")}


@app.post("/valuation/assess")
def valuation(req: ValuationRequest) -> dict[str, Any]:
    return _call(service.assess_valuation, req.payload)


@app.post("/decisions/simulate")
def decision(req: DecisionRequest) -> dict[str, Any]:
    return _call(service.simulate_decision, req.payload)


@app.post("/risk/evaluate")
def risk(req: RiskRequest) -> dict[str, Any]:
    return _call(service.evaluate_risk, req.payload)


# ------------------------------------------------ Phase II product endpoints

def _experiment_store():
    from ..experiments import ExperimentStore
    import os
    os.makedirs(SETTINGS.data_dir, exist_ok=True)
    return ExperimentStore(SETTINGS.experiment_db_path)


@app.get("/deployment")
def deployment() -> dict[str, Any]:
    return {
        "profile": SETTINGS.profile,
        "host": SETTINGS.host,
        "data_dir": SETTINGS.data_dir,
        "simulation_only": SETTINGS.simulation_only,
        "rate_limit_per_minute": SETTINGS.rate_limit_per_minute,
        "token_required": SETTINGS.requires_token,
        "audit_logged": SETTINGS.log_path is not None,
        "capabilities": {
            "offline_research": True,
            "persistent_experiments": True,
            "benchmarks": True,
            "postgres": SETTINGS.profile in ("B", "C"),
            "rbac": SETTINGS.profile in ("B", "C"),
        },
        "note": "Profile labels describe configuration intent; PostgreSQL/RBAC "
                "backends are not implemented in this prototype.",
    }


@app.get("/experiments")
def list_experiments_endpoint() -> dict[str, Any]:
    return {"schema_version": service.SCHEMA_VERSION,
            "experiments": _call(_experiment_store().list)}


@app.get("/experiments/compare")
def compare_experiments(a: str = Query(min_length=1), b: str = Query(min_length=1)) -> dict[str, Any]:
    try:
        return {"schema_version": service.SCHEMA_VERSION,
                **_call(_experiment_store().compare, a, b)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/experiments/{run_id}")
def get_experiment(run_id: str) -> dict[str, Any]:
    rec = _call(_experiment_store().load, run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="unknown run_id")
    return {"schema_version": service.SCHEMA_VERSION, "run_id": run_id, **rec}


@app.get("/benchmarks")
def list_benchmarks() -> dict[str, Any]:
    from ..eval.benchmarks import list_experiments
    return {"schema_version": service.SCHEMA_VERSION, "experiments": list_experiments()}


@app.post("/benchmarks/run")
def run_benchmark_endpoint(req: BenchmarkRunRequest) -> dict[str, Any]:
    from ..eval.benchmarks import run_benchmark
    result = _call(run_benchmark, req.experiment_id, seed=req.seed, scale=req.scale)
    audit_mod.audit("benchmark_run", experiment_id=req.experiment_id, scale=req.scale,
                    seed=req.seed, winner=result.winner, status=result.status)
    return {"schema_version": service.SCHEMA_VERSION, "result": result.to_dict()}


@app.post("/analytics/performance")
def performance_endpoint(req: ReturnsRequest) -> dict[str, Any]:
    from ..eval.performance import performance_metrics
    return {"schema_version": service.SCHEMA_VERSION,
            "metrics": _call(performance_metrics, req.returns,
                             periods_per_year=req.periods_per_year)}


@app.post("/analytics/bootstrap-sharpe")
def bootstrap_sharpe_endpoint(req: BootstrapRequest) -> dict[str, Any]:
    from ..eval.performance import sharpe_confidence_interval
    return {"schema_version": service.SCHEMA_VERSION,
            "result": _call(sharpe_confidence_interval, req.returns,
                            block_size=req.block_size, resamples=req.resamples,
                            confidence=req.confidence, seed=req.seed)}


@app.post("/pretrade/check")
def pretrade_endpoint(req: PreTradeRequest) -> dict[str, Any]:
    from ..eval.governance import OrderIntent, pre_trade_check
    order = OrderIntent(instrument_id=req.instrument_id, side=req.side,
                        quantity=req.quantity, price=req.price,
                        strategy_id=req.strategy_id, ts_ns=req.ts_ns,
                        data_kind=req.data_kind)
    ok, reasons = _call(pre_trade_check, order, positions=req.positions,
                        max_position_qty=req.max_position_qty,
                        blocked_instruments=req.blocked_instruments,
                        require_data_kind=req.require_data_kind)
    audit_mod.audit("pretrade_check", instrument_id=req.instrument_id,
                    permitted=ok, reasons=list(reasons))
    return {"schema_version": service.SCHEMA_VERSION,
            "permitted": ok, "reasons": list(reasons)}


@app.post("/calibration/heston")
def heston_fit_endpoint(req: HestonFitRequest) -> dict[str, Any]:
    from ..calibration.vol_cal import fit_heston_slice
    import numpy as np
    fit = _call(fit_heston_slice, np.asarray(req.strikes), np.asarray(req.prices),
                spot=req.spot, t_ex=req.t_ex, r=req.r)
    return {"schema_version": service.SCHEMA_VERSION, "calibration": fit.to_dict()}


@app.get("/audit")
def audit_endpoint(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    return {"schema_version": service.SCHEMA_VERSION,
            "events": audit_mod.recent_events(limit),
            "persistent_log": SETTINGS.log_path}
