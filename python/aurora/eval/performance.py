"""Advanced strategy performance statistics: ratios, drawdowns, DSR, PBO/CSCV, bootstrap CIs."""

from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np
from scipy.stats import kurtosis, norm, skew

from .risk import historical_var_cvar


def _returns(returns: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("returns must be a finite 1-D series with >= 2 observations")
    return arr


def _drawdown_series(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity)
    return (equity - peak) / np.where(peak == 0.0, 1.0, peak)


def performance_metrics(
    returns: np.ndarray | Sequence[float],
    *,
    periods_per_year: float | None = None,
    equity: np.ndarray | Sequence[float] | None = None,
    trade_pnls: np.ndarray | Sequence[float] | None = None,
    turnover: float | None = None,
    alpha: float = 0.95,
) -> dict[str, float | int | None]:
    """Net-of-cost performance statistics for a periodic return series.

    Returns ratios are annualized only when periods_per_year is supplied; otherwise
    per-period figures are reported. Drawdown metrics use the equity curve when given,
    else the cumulated return index. VaR/CVaR are on losses via eval.risk.
    """
    r = _returns(returns)
    n = r.size
    mean = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    ann = math.sqrt(periods_per_year) if periods_per_year else 1.0
    sharpe = (mean / sd) * ann if sd > 0.0 else 0.0
    downside = r[r < 0.0]
    dd_sd = float(np.sqrt(np.mean(downside * downside))) if downside.size else 0.0
    sortino = (mean / dd_sd) * ann if dd_sd > 0.0 else (math.inf if mean > 0 else 0.0)

    if equity is not None:
        eq = np.asarray(equity, dtype=float)
        if eq.ndim != 1 or eq.size < 2 or not np.all(np.isfinite(eq)):
            raise ValueError("equity must be a finite 1-D series")
    else:
        eq = np.cumprod(1.0 + r)
    dd = _drawdown_series(eq)
    max_dd = float(-np.min(dd))
    # Conditional drawdown at confidence alpha: mean of worst (1-alpha) drawdown observations.
    k = max(1, int(math.ceil((1.0 - alpha) * dd.size)))
    cdd = float(-np.mean(np.sort(dd)[:k]))
    total_ret = float(eq[-1] / eq[0] - 1.0)
    years = n / periods_per_year if periods_per_year else float(n)
    calmar = (total_ret / years) / max_dd if max_dd > 0.0 and years > 0 else 0.0

    tp = np.asarray(trade_pnls, dtype=float) if trade_pnls is not None else None
    if tp is not None:
        if tp.ndim != 1 or tp.size == 0 or not np.all(np.isfinite(tp)):
            raise ValueError("trade_pnls must be a finite non-empty 1-D series")
        gains = float(tp[tp > 0].sum())
        losses = float(-tp[tp < 0].sum())
        profit_factor = gains / losses if losses > 0 else (math.inf if gains > 0 else 0.0)
        hit_rate = float(np.mean(tp > 0))
    else:
        profit_factor = None
        hit_rate = float(np.mean(r > 0))

    var, cvar, _ = historical_var_cvar(r, alpha)
    return {
        "n_obs": int(n),
        "mean_return": mean,
        "volatility": sd,
        "skewness": float(skew(r, bias=False)) if n > 2 else 0.0,
        "excess_kurtosis": float(kurtosis(r, fisher=True, bias=False)) if n > 3 else 0.0,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": max_dd,
        "conditional_drawdown": cdd,
        "total_return": total_ret,
        "profit_factor": profit_factor,
        "hit_rate": hit_rate,
        "exposure": float(np.mean(r != 0.0)),
        "var": float(var),
        "cvar": float(cvar),
        "turnover": turnover,
    }


def deflated_sharpe_ratio(
    returns: np.ndarray | Sequence[float],
    n_trials: int,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Bailey & Lopez de Prado deflated Sharpe ratio.

    Returns the probability that the observed Sharpe exceeds the expected maximum
    Sharpe under the null of no skill across n_trials independent trials.
    """
    r = _returns(returns)
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    n = r.size
    mean, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    if sd <= 0.0:
        return {"sharpe": 0.0, "sr_star": 0.0, "dsr": 0.0, "n_trials": int(n_trials)}
    sr = mean / sd * math.sqrt(periods_per_year)
    g3 = float(skew(r, bias=False)) if n > 2 else 0.0
    g4 = float(kurtosis(r, fisher=False, bias=False)) if n > 3 else 3.0
    # Per-period variance of the Sharpe estimator (Lo 2002 / Bailey-LdP approximation).
    var_sr = (1.0 - g3 * (mean / sd) + (g4 - 1.0) / 4.0 * (mean / sd) ** 2) / max(1, n - 1)
    var_sr = max(var_sr, 1e-12)
    # Expected maximum Sharpe under the null across N trials (Euler-Mascheroni approx).
    euler = 0.5772156649015329
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    # Work in per-period Sharpe units to keep the formula consistent.
    sr_period = mean / sd
    var_sr_period = var_sr
    sr_star_period = math.sqrt(var_sr_period) * ((1.0 - euler) * z1 + euler * z2)
    denom = math.sqrt(max(1e-18, 1.0 - g3 * sr_period + (g4 - 1.0) / 4.0 * sr_period * sr_period))
    dsr = float(norm.cdf((sr_period - sr_star_period) * math.sqrt(n - 1) / denom))
    return {"sharpe": float(sr), "sr_star": float(sr_star_period * math.sqrt(periods_per_year)), "dsr": dsr, "n_trials": int(n_trials)}


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray | Sequence[Sequence[float]],
    n_blocks: int = 16,
    metric: str = "sharpe",
) -> dict[str, float | int]:
    """Combinatorially symmetric cross-validation PBO (Bailey et al.).

    Splits the T x N matrix of strategy returns into n_blocks contiguous blocks,
    enumerates all train/test block combinations, and measures how often the
    in-sample best strategy ranks below median out-of-sample. Returns PBO in [0,1];
    lower is better. metric selects the ranking statistic ('sharpe' or 'mean').
    """
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2 or not np.all(np.isfinite(R)):
        raise ValueError("returns_matrix must be finite T x N")
    T, N = R.shape
    if n_blocks < 4 or n_blocks % 2 != 0 or n_blocks > T:
        raise ValueError("n_blocks must be even, >= 4 and <= T")
    if metric not in ("sharpe", "mean"):
        raise ValueError("metric must be 'sharpe' or 'mean'")

    def stat(mat: np.ndarray) -> np.ndarray:
        if metric == "mean":
            return mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        mu = mat.mean(axis=0)
        return np.where(sd > 0.0, mu / sd, 0.0)

    bounds = np.linspace(0, T, n_blocks + 1).astype(int)
    logits: list[float] = []
    half = n_blocks // 2
    for is_blocks in itertools.combinations(range(n_blocks), half):
        is_idx = np.concatenate([np.arange(bounds[b], bounds[b + 1]) for b in is_blocks])
        oos_mask = np.ones(n_blocks, dtype=bool)
        oos_mask[list(is_blocks)] = False
        oos_idx = np.concatenate([np.arange(bounds[b], bounds[b + 1]) for b in np.flatnonzero(oos_mask)])
        is_stat = stat(R[is_idx])
        oos_stat = stat(R[oos_idx])
        best = int(np.argmax(is_stat))
        # Relative rank of the IS-best strategy among all strategies OOS, in [0,1].
        order = np.argsort(oos_stat)
        rank = int(np.flatnonzero(order == best)[0])
        omega = (rank + 0.5) / N
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))
    logits_arr = np.asarray(logits)
    pbo = float(np.mean(logits_arr < 0.0))
    return {
        "pbo": pbo,
        "mean_logit": float(np.mean(logits_arr)),
        "n_combinations": int(logits_arr.size),
        "n_strategies": int(N),
        "n_blocks": int(n_blocks),
        "metric": metric,
    }


def sharpe_confidence_interval(
    returns: np.ndarray | Sequence[float],
    *,
    block_size: int = 5,
    resamples: int = 1000,
    confidence: float = 0.95,
    periods_per_year: float = 252.0,
    seed: int = 0,
) -> dict[str, float]:
    """Circular moving-block bootstrap CI for the annualized Sharpe ratio."""
    r = _returns(returns)
    if not 0.0 < confidence < 1.0 or resamples < 2 or not 1 <= block_size <= r.size:
        raise ValueError("invalid confidence, resamples or block size")
    rng = np.random.default_rng(seed)
    ann = math.sqrt(periods_per_year)
    estimates = np.empty(resamples)
    offsets = np.arange(block_size)
    n_blocks = math.ceil(r.size / block_size)
    for i in range(resamples):
        starts = rng.integers(0, r.size, size=n_blocks)
        idx = ((starts[:, None] + offsets) % r.size).ravel()[: r.size]
        samp = r[idx]
        sd = float(np.std(samp, ddof=1))
        estimates[i] = (float(np.mean(samp)) / sd * ann) if sd > 0 else 0.0
    lo, hi = np.quantile(estimates, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0])
    point = float(np.mean(r) / np.std(r, ddof=1) * ann) if np.std(r, ddof=1) > 0 else 0.0
    return {"sharpe": point, "ci_lower": float(lo), "ci_upper": float(hi), "resamples": int(resamples)}


def regime_stability(
    returns: np.ndarray | Sequence[float],
    *,
    n_regimes: int = 3,
    window: int = 20,
    periods_per_year: float = 252.0,
) -> dict[str, object]:
    """Split observations into volatility regimes and report per-regime Sharpe."""
    r = _returns(returns)
    if n_regimes < 2 or window < 2 or r.size < window * n_regimes:
        raise ValueError("insufficient observations for regime analysis")
    vol = np.empty(r.size)
    for i in range(r.size):
        lo = max(0, i - window + 1)
        seg = r[lo: i + 1]
        vol[i] = float(np.std(seg, ddof=1)) if seg.size > 1 else 0.0
    # Assign regimes by volatility rank so every regime is populated even when
    # the volatility distribution is multimodal (quantile edges can coincide).
    order = np.argsort(vol, kind="stable")
    regime_id = np.empty(r.size, dtype=int)
    regime_id[order] = np.minimum((np.arange(r.size) * n_regimes) // r.size, n_regimes - 1)
    regimes: list[dict[str, float | int]] = []
    sharpes: list[float] = []
    for j in range(n_regimes):
        mask = regime_id == j
        sub = r[mask]
        if sub.size < 2:
            continue
        m = performance_metrics(sub, periods_per_year=periods_per_year)
        regimes.append({"regime": j, "n": int(sub.size), "vol_mean": float(np.mean(vol[mask])), "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"]})
        sharpes.append(float(m["sharpe"]))
    if len(sharpes) < 2:
        raise ValueError("too few populated regimes")
    return {
        "regimes": regimes,
        "sharpe_dispersion": float(np.std(sharpes)),
        "sharpe_min": float(np.min(sharpes)),
        "sharpe_max": float(np.max(sharpes)),
        "n_regimes": len(regimes),
    }
