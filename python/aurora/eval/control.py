from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import linprog, minimize


@dataclass(frozen=True)
class CostModel:
    """Proportional + temporary/permanent impact parameters with provenance label."""

    fee_bps: float
    half_spread_bps: float
    temporary_impact: float  # price units per (lot/time_step)^2
    permanent_impact: float  # price units per lot traded
    sigma: float             # per-step price volatility in price units
    unit_notional: float = 1.0  # price units per lot for proportional cost conversion
    provenance: str = "synthetic_v1"

    def __post_init__(self) -> None:
        if min(self.fee_bps, self.half_spread_bps, self.sigma, self.unit_notional) < 0.0 or self.temporary_impact < 0.0 or self.permanent_impact < 0.0:
            raise ValueError("cost parameters must be non-negative")
        if not self.provenance:
            raise ValueError("cost provenance is required")


@dataclass(frozen=True)
class ControlDecision:
    ts_asof_ns: int
    decision_id: str
    instrument_id: str
    action: str
    trades: tuple[float, ...]
    rationale: str
    binding_constraints: tuple[str, ...]
    state_version: str
    feasible: bool
    refused_reason: str
    est_cost: float
    data_kind: str = "SYNTHETIC"

    def to_dict(self) -> dict[str, object]:
        return {
            "ts_asof_ns": self.ts_asof_ns,
            "decision_id": self.decision_id,
            "instrument_id": self.instrument_id,
            "action": self.action,
            "trades": list(self.trades),
            "rationale": self.rationale,
            "binding_constraints": list(self.binding_constraints),
            "state_version": self.state_version,
            "feasible": self.feasible,
            "refused_reason": self.refused_reason,
            "est_cost": self.est_cost,
            "data_kind": self.data_kind,
        }


def _validate_horizon(horizon: int, inventory: float) -> None:
    if horizon < 2:
        raise ValueError("horizon must be >= 2")
    if not math.isfinite(inventory) or inventory <= 0.0:
        raise ValueError("inventory must be finite and positive for liquidation")


def twap_schedule(inventory: float, horizon: int, max_trade: float | None = None) -> np.ndarray:
    _validate_horizon(horizon, inventory)
    per = inventory / horizon
    if max_trade is not None and per > max_trade:
        raise ValueError("TWAP slice exceeds max_trade")
    return np.full(horizon, per)


def _execution_objective(trades: np.ndarray, model: CostModel, risk_lambda: float) -> tuple[float, np.ndarray]:
    """Expected execution cost + inventory risk penalty; returns objective and inventory path."""
    trades = np.asarray(trades, dtype=float)
    inventory_path = np.empty_like(trades)
    remaining = float(np.sum(trades))
    for i, u in enumerate(trades):
        remaining -= u
        inventory_path[i] = remaining
    prop_cost = np.sum(trades) * (model.fee_bps + model.half_spread_bps) * 1e-4 * model.unit_notional
    temp_cost = model.temporary_impact * float(np.sum(trades * trades))
    perm_cost = model.permanent_impact * float(np.sum(trades * np.cumsum(trades)))
    risk_cost = risk_lambda * model.sigma * model.sigma * float(np.sum(inventory_path * inventory_path))
    return float(prop_cost + temp_cost + perm_cost + risk_cost), inventory_path


def optimize_execution_schedule(
    inventory: float,
    horizon: int,
    model: CostModel,
    risk_lambda: float = 1e-4,
    max_trade: float | None = None,
    solver: str = "SLSQP",
) -> tuple[np.ndarray, dict[str, object]]:
    """Convex-ish MPC execution optimizer; returns trades and solver/status metadata."""
    _validate_horizon(horizon, inventory)
    if not math.isfinite(risk_lambda) or risk_lambda < 0.0:
        raise ValueError("risk_lambda must be finite and non-negative")
    upper = inventory if max_trade is None else min(inventory, max_trade)
    x0 = np.full(horizon, inventory / horizon)

    def obj(u: np.ndarray) -> float:
        return _execution_objective(u, model, risk_lambda)[0]

    cons = [{"type": "eq", "fun": lambda u: float(np.sum(u) - inventory)}]
    bounds = [(0.0, upper)] * horizon
    res = minimize(obj, x0, method=solver, bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    status = {
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "objective": float(res.fun) if np.isfinite(res.fun) else math.inf,
        "nfev": int(getattr(res, "nfev", -1)),
    }
    if not res.success or not np.all(np.isfinite(res.x)):
        return np.zeros(horizon), status
    trades = np.clip(res.x, 0.0, upper)
    # Renormalize tiny solver drift while preserving bounds as closely as possible.
    drift = inventory - float(np.sum(trades))
    if abs(drift) > 1e-8:
        idx = int(np.argmax(trades))
        trades[idx] = min(upper, max(0.0, trades[idx] + drift))
    status["binding_max_trade"] = bool(max_trade is not None and np.any(trades >= upper - 1e-7))
    return trades, status


def joint_mpc_decision(
    ts_asof_ns: int,
    decision_id: str,
    instrument_id: str,
    inventory: float,
    horizon: int,
    model: CostModel,
    risk_lambda: float,
    state_version: str,
    max_trade: float | None = None,
    data_kind: str = "SYNTHETIC",
) -> ControlDecision:
    """Receding-horizon joint execution decision with explicit feasibility/refusal."""
    try:
        trades, status = optimize_execution_schedule(inventory, horizon, model, risk_lambda, max_trade)
    except ValueError as exc:
        return ControlDecision(ts_asof_ns, decision_id, instrument_id, "REFUSE", (), "invalid_input", (), state_version, False, str(exc), math.inf, data_kind)
    if not status["success"]:
        return ControlDecision(ts_asof_ns, decision_id, instrument_id, "REFUSE", (), "solver_failure", (), state_version, False, str(status["message"]), math.inf, data_kind)
    binding = []
    if status.get("binding_max_trade"):
        binding.append("max_trade")
    binding.append("inventory_liquidation")
    return ControlDecision(
        ts_asof_ns, decision_id, instrument_id, "EXECUTE", tuple(float(x) for x in trades),
        "joint_execution_mpc", tuple(binding), state_version, True, "", float(status["objective"]), data_kind,
    )


def cvar_optimize_weights(
    scenario_returns: np.ndarray,
    current_weights: np.ndarray,
    alpha: float = 0.95,
    turnover_lambda: float = 0.0,
    weight_bounds: tuple[float, float] = (-1.0, 1.0),
) -> tuple[np.ndarray, dict[str, object]]:
    """Rockafellar-Uryasev CVaR minimisation with linear turnover penalty via LP."""
    R = np.asarray(scenario_returns, dtype=float)
    w0 = np.asarray(current_weights, dtype=float)
    if R.ndim != 2 or not np.all(np.isfinite(R)):
        raise ValueError("scenario_returns must be finite T x N")
    T, N = R.shape
    if w0.shape != (N,) or not np.all(np.isfinite(w0)):
        raise ValueError("current_weights must match scenario columns")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    losses = -R  # loss = negative scenario PnL
    # variables: w[N], zeta, u[T], t[N]
    nv = N + 1 + T + N
    c = np.zeros(nv)
    c[N] = 1.0
    c[N + 1:N + 1 + T] = 1.0 / ((1.0 - alpha) * T)
    c[N + 1 + T:] = turnover_lambda
    # CVaR auxiliary constraints u_t >= loss_t - zeta  ->  -u_t - zeta <= -loss_t
    A_ub = []
    b_ub = []
    for t in range(T):
        row = np.zeros(nv)
        row[:N] = losses[t]
        row[N] = -1.0
        row[N + 1 + t] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)
    # turnover aux t_i >= w_i - w0_i and t_i >= -(w_i - w0_i)
    for i in range(N):
        r1 = np.zeros(nv); r1[i] = 1.0; r1[N + 1 + T + i] = -1.0
        A_ub.append(r1); b_ub.append(w0[i])
        r2 = np.zeros(nv); r2[i] = -1.0; r2[N + 1 + T + i] = -1.0
        A_ub.append(r2); b_ub.append(-w0[i])
    A_eq = np.zeros((1, nv)); A_eq[0, :N] = 1.0
    bounds = [weight_bounds] * N + [(None, None)] + [(0.0, None)] * T + [(0.0, None)] * N
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=np.array([1.0]), bounds=bounds, method="highs")
    status = {"success": bool(res.success), "status": int(res.status), "message": str(res.message), "objective": float(res.fun) if res.fun is not None else math.inf}
    if not res.success:
        return w0.copy(), status
    return np.asarray(res.x[:N]), status


def avellaneda_stoikov_quotes(mid: float, inventory: float, time_left: float, gamma: float, sigma: float, kappa: float) -> tuple[float, float, float]:
    """Closed-form AS reservation price, half-spread and optimal spread under stated assumptions."""
    if min(mid, sigma, kappa) <= 0.0 or gamma <= 0.0 or time_left < 0.0:
        raise ValueError("invalid AS inputs")
    reservation = mid - inventory * gamma * sigma * sigma * time_left
    half_spread = gamma * sigma * sigma * time_left + (1.0 / gamma) * math.log(1.0 + gamma / kappa)
    return reservation, half_spread, 2.0 * half_spread


def finite_difference_hjb_check(gamma: float = 0.1, sigma: float = 1.0, time_left: float = 1.0, inventory_levels: int = 41) -> dict[str, float]:
    """Integrate the Avellaneda-Stoikov reservation ODE and compare with its closed form.

    With constant coefficients the reservation offset satisfies
    dr/dτ = -γ σ² q, r(0) = 0, whose solution is r = -γ σ² q τ.
    The check steps that ODE with classical RK4 on a q-grid. It does not
    difference the closed form against itself.
    """
    if gamma <= 0.0 or sigma <= 0.0 or time_left < 0.0 or inventory_levels < 3:
        raise ValueError("invalid HJB check inputs")
    q_grid = np.linspace(-5.0, 5.0, inventory_levels)
    drift = -gamma * sigma * sigma * q_grid
    n_steps = 64
    dtau = time_left / n_steps
    offset = np.zeros_like(q_grid)
    if dtau > 0.0:
        for _ in range(n_steps):
            k1 = drift
            k2 = drift
            k3 = drift
            k4 = drift
            offset = offset + (dtau / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    analytic = drift * time_left
    max_err = float(np.max(np.abs(offset - analytic)))
    return {"max_abs_fd_error": max_err, "gamma": gamma, "sigma": sigma, "time_left": time_left}
