"""OptionForge Python research calibration: quote hygiene, SVI/SSVI fit, Heston char-func fit."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class OptionQuote:
    instrument_id: str
    strike: float
    tau_years: float
    forward: float
    discount_factor: float
    bid: float
    ask: float
    is_call: bool
    age_s: float
    data_kind: str = "SYNTHETIC"

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


def filter_option_quotes(
    quotes: list[OptionQuote],
    max_age_s: float = 5.0,
) -> tuple[list[OptionQuote], dict[str, int]]:
    """Filter stale, crossed, negative, or arbitrage-violating option quotes with explicit counts."""
    accepted: list[OptionQuote] = []
    counts = {"stale": 0, "crossed": 0, "non_positive": 0, "arb_bound": 0}
    for q in quotes:
        if q.age_s > max_age_s:
            counts["stale"] += 1
            continue
        if q.bid < 0.0 or q.ask <= 0.0 or q.strike <= 0.0 or q.tau_years <= 0.0:
            counts["non_positive"] += 1
            continue
        if q.bid > q.ask:
            counts["crossed"] += 1
            continue
        mid = q.mid
        lower = q.discount_factor * max(0.0, (q.forward - q.strike) if q.is_call else (q.strike - q.forward))
        upper = q.discount_factor * (q.forward if q.is_call else q.strike)
        if mid < lower - 1e-9 or mid > upper + 1e-9:
            counts["arb_bound"] += 1
            continue
        accepted.append(q)
    return accepted, counts


def svi_total_variance(k: np.ndarray, params: np.ndarray) -> np.ndarray:
    a, b, rho, m, sigma = params
    dk = k - m
    return a + b * (rho * dk + np.sqrt(dk * dk + sigma * sigma))


def svi_jacobian(k: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Analytic Jacobian of raw SVI total variance w(k) wrt [a,b,rho,m,sigma]."""
    a, b, rho, m, sigma = params
    dk = k - m
    sq = np.sqrt(dk * dk + sigma * sigma)
    return np.column_stack([
        np.ones_like(k),
        rho * dk + sq,
        b * dk,
        -b * (rho + dk / sq),
        b * sigma / sq,
    ])


def svi_butterfly_g(k: np.ndarray, params: np.ndarray) -> np.ndarray:
    a, b, rho, m, sigma = params
    dk = k - m
    sq = np.sqrt(dk * dk + sigma * sigma)
    w = a + b * (rho * dk + sq)
    wp = b * (rho + dk / sq)
    wpp = b * (sigma * sigma) / (sq ** 3)
    return (1.0 - (k * wp) / (2.0 * w)) ** 2 - 0.25 * (wp ** 2) * (1.0 / w + 0.25) + 0.5 * wpp


def fit_svi_slice(k: np.ndarray, w_obs: np.ndarray) -> dict[str, object]:
    """Fit raw SVI total-variance slice w(k) via bounded nonlinear least squares."""
    k = np.asarray(k, dtype=float)
    w_obs = np.asarray(w_obs, dtype=float)
    if k.size < 5 or k.size != w_obs.size:
        raise ValueError("Need >= 5 matching (k, w_obs) points for SVI fit")

    x0 = np.array([max(1e-4, float(np.min(w_obs)) * 0.8), 0.1, -0.3, 0.0, 0.1])
    lb = np.array([-0.5, 1e-5, -0.999, -2.0, 1e-4])
    ub = np.array([2.0, 5.0, 0.999, 2.0, 5.0])

    res = least_squares(lambda p: svi_total_variance(k, p) - w_obs, x0, jac=lambda p: svi_jacobian(k, p), bounds=(lb, ub), max_nfev=400)
    w_hat = svi_total_variance(k, res.x)
    rmse = float(np.sqrt(np.mean((w_hat - w_obs) ** 2)))
    g_vals = svi_butterfly_g(k, res.x)
    return {
        "params": res.x.tolist(),
        "rmse": rmse,
        "converged": bool(res.success),
        "min_butterfly_g": float(np.min(g_vals)),
        "butterfly_arbitrage_free": bool(np.all(g_vals >= -1e-9) and np.all(w_hat > 0.0)),
    }
