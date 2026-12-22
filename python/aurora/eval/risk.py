from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass(frozen=True)
class RiskLimits:
    max_var: float = math.inf
    max_cvar: float = math.inf
    max_drawdown_pct: float = math.inf
    max_gross_notional: float = math.inf
    max_abs_net_delta: float = math.inf
    max_stale_sources: int = 0
    provenance: str = "synthetic_v1"

    def __post_init__(self) -> None:
        if min(self.max_var, self.max_cvar, self.max_drawdown_pct, self.max_gross_notional, self.max_abs_net_delta) < 0.0:
            raise ValueError("risk limits must be non-negative")
        if self.max_stale_sources < 0:
            raise ValueError("max_stale_sources must be non-negative")


@dataclass(frozen=True)
class RiskReport:
    ts_asof_ns: int
    decision_id: str
    approved: bool
    breach_codes: tuple[str, ...]
    gross_notional: float
    net_delta: float
    net_vega: float
    drawdown_pct: float
    stale_sources: tuple[str, ...]
    var: float
    cvar: float
    scenario: str
    provenance: str
    data_kind: str
    model_version: str

    def to_dict(self) -> dict[str, object]:
        return {
            "ts_asof_ns": self.ts_asof_ns,
            "decision_id": self.decision_id,
            "approved": self.approved,
            "breach_codes": list(self.breach_codes),
            "gross_notional": self.gross_notional,
            "net_delta": self.net_delta,
            "net_vega": self.net_vega,
            "drawdown_pct": self.drawdown_pct,
            "stale_sources": list(self.stale_sources),
            "var": self.var,
            "cvar": self.cvar,
            "scenario": self.scenario,
            "provenance": self.provenance,
            "data_kind": self.data_kind,
            "model_version": self.model_version,
        }


def _losses(returns: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("returns must be a finite 1-D series")
    return -arr


def historical_var_cvar(returns: np.ndarray | Sequence[float], alpha: float = 0.95) -> tuple[float, float, int]:
    """Historical VaR/CVaR on losses; returns (var, cvar, tail_count)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    loss = _losses(returns)
    var = float(np.quantile(loss, alpha, method="inverted_cdf"))
    tail = loss[loss >= var]
    # Integrate the empirical quantile function, including fractional mass
    # at the cutoff. This remains correct when observations are tied.
    cvar = var + float(np.maximum(loss - var, 0.0).mean()) / (1.0 - alpha)
    return var, cvar, int(tail.size)


def historical_risk_interval(
    returns: np.ndarray | Sequence[float], alpha: float = 0.95,
    confidence: float = 0.95, resamples: int = 1000, block_size: int = 1, seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals from a circular moving-block bootstrap.

    Block size one assumes independent observations. Longer blocks retain local
    dependence within blocks. Intervals do not account for model misspecification.
    """
    arr = -_losses(returns)
    if not 0 < confidence < 1 or resamples < 2 or not 1 <= block_size <= arr.size:
        raise ValueError("invalid bootstrap confidence, resamples or block size")
    historical_var_cvar(arr, alpha)
    rng = np.random.default_rng(seed)
    estimates = np.empty((resamples, 2))
    offsets = np.arange(block_size)
    n_blocks = math.ceil(arr.size / block_size)
    for i in range(resamples):
        starts = rng.integers(0, arr.size, size=n_blocks)
        indices = ((starts[:, None] + offsets) % arr.size).ravel()[:arr.size]
        estimates[i] = historical_var_cvar(arr[indices], alpha)[:2]
    bounds = np.quantile(estimates, [(1 - confidence) / 2, (1 + confidence) / 2], axis=0)
    return {"var": (float(bounds[0, 0]), float(bounds[1, 0])),
            "cvar": (float(bounds[0, 1]), float(bounds[1, 1]))}


def parametric_var_cvar(returns: np.ndarray | Sequence[float], alpha: float = 0.95) -> tuple[float, float]:
    """Gaussian parametric VaR/CVaR reference for comparison tests."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("returns must be a finite 1-D series")
    mu, sd = float(np.mean(arr)), float(np.std(arr, ddof=1))
    if sd <= 0.0:
        return -mu, -mu
    z = float(norm.ppf(alpha))
    var = -mu + sd * z
    cvar = -mu + sd * norm.pdf(z) / (1.0 - alpha)
    return float(var), float(cvar)


def evt_pot_cvar(returns: np.ndarray | Sequence[float], alpha: float = 0.95, threshold_quantile: float = 0.8, min_exceedances: int = 30) -> dict[str, float | int | bool]:
    """Peaks-over-threshold GPD tail estimate; refuses when tail sample is too small."""
    if not 0.0 < threshold_quantile <= alpha < 1.0 or min_exceedances < 1:
        raise ValueError("require 0 < threshold_quantile <= alpha < 1 and positive minimum")
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or arr.size < min_exceedances + 10 or not np.all(np.isfinite(arr)):
        raise ValueError("insufficient observations for EVT POT")
    loss = -arr
    threshold = float(np.quantile(loss, threshold_quantile))
    excess = loss[loss > threshold] - threshold
    if excess.size < min_exceedances:
        return {"supported": False, "reason": "too_few_tail_observations", "exceedances": int(excess.size)}

    def nll(params: np.ndarray) -> float:
        xi, beta = params
        if beta <= 1e-9 or abs(xi) > 2.0:
            return 1e12
        z = 1.0 + xi * excess / beta
        if np.any(z <= 0.0):
            return 1e12
        if abs(xi) < 1e-8:
            return float(len(excess) * math.log(beta) + np.sum(excess) / beta)
        return float(len(excess) * math.log(beta) + (1.0 + 1.0 / xi) * np.sum(np.log(z)))

    res = minimize(nll, np.array([0.1, max(1e-6, float(np.std(excess)))]), method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-8})
    if not res.success or not np.all(np.isfinite(res.x)):
        return {"supported": False, "reason": "gpd_fit_failed", "exceedances": int(excess.size)}
    xi, beta = float(res.x[0]), float(res.x[1])
    # CVaR_alpha approx threshold + mean excess scaled to tail probability (GPD mean residual for xi<1).
    tail_prob = 1.0 - threshold_quantile
    empirical_tail = excess.size / arr.size
    ratio = empirical_tail / (1.0 - alpha)
    if ratio < 1.0:
        return {"supported": False, "reason": "quantile_below_threshold", "exceedances": int(excess.size)}
    excess_var = beta * math.log(ratio) if abs(xi) < 1e-8 else beta * math.expm1(xi * math.log(ratio)) / xi
    var = threshold + excess_var
    cvar = var + (beta + xi * excess_var) / (1.0 - xi) if xi < 1.0 else math.inf
    return {"supported": True, "xi": xi, "beta": beta, "threshold": threshold, "exceedances": int(excess.size), "var_estimate": float(var), "cvar_estimate": float(cvar), "tail_prob": float(empirical_tail)}


def shrinkage_covariance(returns: np.ndarray, shrinkage: float = 0.2) -> np.ndarray:
    """Constant-variance shrinkage target for covariance (Ledoit-Wolf style)."""
    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or R.shape[0] < 3 or R.shape[1] < 1 or not np.all(np.isfinite(R)):
        raise ValueError("returns must be finite T x N")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0,1]")
    sample = np.cov(R, rowvar=False, ddof=1)
    if sample.ndim == 0:
        sample = np.array([[float(sample)]])
    mu = float(np.mean(np.diag(sample)))
    target = mu * np.eye(sample.shape[0])
    return (1.0 - shrinkage) * sample + shrinkage * target


def greek_attribution(greeks: dict[str, float], shocks: dict[str, float]) -> dict[str, float]:
    """Second-order Greek attribution; full revaluation remains the authoritative check."""
    needed = {"delta", "gamma", "vega", "theta"}
    if not needed.issubset(greeks) or not {"dS", "dSigma", "dt_years"}.issubset(shocks):
        raise ValueError("greeks and shocks must include delta/gamma/vega/theta and dS/dSigma/dt_years")
    dS, dSig, dt = shocks["dS"], shocks["dSigma"], shocks["dt_years"]
    contrib = {
        "delta": greeks["delta"] * dS,
        "gamma": 0.5 * greeks["gamma"] * dS * dS,
        "vega": greeks["vega"] * dSig,
        "theta": greeks["theta"] * dt,
    }
    contrib["total"] = float(sum(contrib.values()))
    return contrib


def apply_stress(returns: np.ndarray, scenario: str) -> np.ndarray:
    """Deterministic model-conditional stress transforms on a return matrix."""
    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or not np.all(np.isfinite(R)):
        raise ValueError("returns must be finite T x N")
    if scenario == "liquidity_collapse":
        return R * 2.5 - 0.002
    if scenario == "volatility_jump":
        return R * 3.0
    if scenario == "correlation_break":
        # Flip sign of second-half cross-asset comovement deterministically.
        out = R.copy()
        if out.shape[1] >= 2:
            out[:, 1:] *= -1.0
        return out
    if scenario == "stale_feed":
        out = R.copy()
        out[-max(1, out.shape[0] // 10):, :] = 0.0
        return out
    raise ValueError(f"unknown scenario '{scenario}'")


def counterfactual_loss(base_returns: np.ndarray, shocked_returns: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Model-conditional intervention: difference in portfolio loss, not a causal claim."""
    B = np.asarray(base_returns, dtype=float)
    S = np.asarray(shocked_returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    if B.shape != S.shape or B.ndim != 2 or w.shape != (B.shape[1],):
        raise ValueError("aligned T x N returns and N weights required")
    base_loss = -B @ w
    shock_loss = -S @ w
    return {
        "base_mean_loss": float(np.mean(base_loss)),
        "counterfactual_mean_loss": float(np.mean(shock_loss)),
        "incremental_loss": float(np.mean(shock_loss - base_loss)),
        "base_var": historical_var_cvar(-base_loss, 0.95)[0],
        "counterfactual_var": historical_var_cvar(-shock_loss, 0.95)[0],
    }


def evaluate_limits(
    ts_asof_ns: int,
    decision_id: str,
    returns_history: np.ndarray | Sequence[float],
    gross_notional: float,
    net_delta: float,
    net_vega: float,
    drawdown_pct: float,
    stale_sources: Sequence[str],
    limits: RiskLimits,
    scenario: str = "historical",
    alpha: float = 0.95,
    data_kind: str = "SYNTHETIC",
    model_version: str = "risk_v1",
) -> RiskReport:
    """Produce a RiskReport and approve only when every configured limit is satisfied."""
    if not math.isfinite(gross_notional) or gross_notional < 0.0:
        raise ValueError("gross_notional must be finite and non-negative")
    for name, val in (("net_delta", net_delta), ("net_vega", net_vega), ("drawdown_pct", drawdown_pct)):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    var, cvar, _ = historical_var_cvar(returns_history, alpha)
    breaches: list[str] = []
    if var > limits.max_var:
        breaches.append("VAR_LIMIT")
    if cvar > limits.max_cvar:
        breaches.append("CVAR_LIMIT")
    if drawdown_pct > limits.max_drawdown_pct:
        breaches.append("DRAWDOWN_LIMIT")
    if gross_notional > limits.max_gross_notional:
        breaches.append("GROSS_NOTIONAL_LIMIT")
    if abs(net_delta) > limits.max_abs_net_delta:
        breaches.append("NET_DELTA_LIMIT")
    if len(stale_sources) > limits.max_stale_sources:
        breaches.append("STALE_SOURCE_LIMIT")
    return RiskReport(
        ts_asof_ns=ts_asof_ns, decision_id=decision_id, approved=not breaches,
        breach_codes=tuple(breaches), gross_notional=float(gross_notional), net_delta=float(net_delta),
        net_vega=float(net_vega), drawdown_pct=float(drawdown_pct), stale_sources=tuple(stale_sources),
        var=float(var), cvar=float(cvar), scenario=scenario, provenance=limits.provenance,
        data_kind=data_kind, model_version=model_version,
    )


def limit_action(report: RiskReport) -> str:
    """Single path by which risk limits constrain Phase 13 decisions."""
    return "ALLOW" if report.approved else "BLOCK"


def mean_excess_function(returns: np.ndarray | Sequence[float], quantiles: Sequence[float] = (0.7, 0.8, 0.9)) -> list[dict[str, float]]:
    """Mean residual life e(u)=E[L-u | L>u]. Exponential tails are flat in u; GPD tails are linear."""
    loss = _losses(returns)
    rows: list[dict[str, float]] = []
    for q in quantiles:
        qf = float(q)
        if not 0.0 < qf < 1.0:
            raise ValueError("quantiles must lie in (0,1)")
        threshold = float(np.quantile(loss, qf))
        excess = loss[loss > threshold] - threshold
        rows.append({
            "quantile": qf,
            "threshold": threshold,
            "mean_excess": float(np.mean(excess)) if excess.size else math.nan,
            "exceedances": float(excess.size),
        })
    return rows


def evt_threshold_sensitivity(returns: np.ndarray | Sequence[float], alpha: float = 0.99, quantiles: Sequence[float] = (0.8, 0.85, 0.9)) -> dict[str, float]:
    """Refit the GPD at neighbouring thresholds and report the range of tail estimates."""
    estimates: list[float] = []
    xis: list[float] = []
    for q in quantiles:
        fit = evt_pot_cvar(returns, alpha=alpha, threshold_quantile=float(q), min_exceedances=20)
        if fit.get("supported"):
            estimates.append(float(fit["cvar_estimate"]))
            xis.append(float(fit["xi"]))
    if not estimates:
        return {"supported": 0.0, "cvar_min": math.nan, "cvar_max": math.nan, "xi_min": math.nan, "xi_max": math.nan}
    return {
        "supported": 1.0,
        "cvar_min": float(min(estimates)),
        "cvar_max": float(max(estimates)),
        "xi_min": float(min(xis)),
        "xi_max": float(max(xis)),
    }


def kupiec_pof(violations: int, trials: int, alpha: float = 0.05) -> float:
    """Kupiec unconditional coverage p-value for VaR exceptions."""
    if trials <= 0 or violations < 0 or violations > trials or not 0.0 < alpha < 1.0:
        raise ValueError("invalid violation counts")
    p_hat = violations / trials
    p0 = alpha
    eps = 1e-15
    ll = violations * math.log(max(p_hat, eps)) + (trials - violations) * math.log(max(1.0 - p_hat, eps))
    ll0 = violations * math.log(p0) + (trials - violations) * math.log(1.0 - p0)
    stat = -2.0 * (ll0 - ll)
    # chi2(1) survival via erfc(sqrt(x/2))
    return float(math.erfc(math.sqrt(max(0.0, stat) / 2.0)))


def christoffersen_independence(violations: Sequence[int]) -> float:
    """Christoffersen independence test p-value for exception indicator series."""
    v = np.asarray(violations, dtype=int)
    if v.ndim != 1 or v.size < 3 or not np.all((v == 0) | (v == 1)):
        raise ValueError("violations must be a binary 1-D series")
    n00 = n01 = n10 = n11 = 0
    for a, b in zip(v[:-1], v[1:]):
        if a == 0 and b == 0: n00 += 1
        elif a == 0 and b == 1: n01 += 1
        elif a == 1 and b == 0: n10 += 1
        else: n11 += 1
    if min(n00 + n01, n10 + n11, n00 + n10, n01 + n11) == 0:
        return 1.0
    pi0 = n01 / max(1, n00 + n01)
    pi1 = (n11) / max(1, n11 + n10)
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    eps = 1e-15
    def term(n, p):
        return 0.0 if n == 0 else n * math.log(max(p, eps))
    ll0 = term(n00, 1 - pi) + term(n01, pi) + term(n10, 1 - pi) + term(n11, pi)
    ll1 = term(n00, 1 - pi0) + term(n01, pi0) + term(n10, 1 - pi1) + term(n11, pi1)
    stat = -2.0 * (ll0 - ll1)
    return float(math.erfc(math.sqrt(max(0.0, stat) / 2.0)))
