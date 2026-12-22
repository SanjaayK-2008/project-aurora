"""StatArb Python research calibration: Engle-Granger, Johansen trace test, Kalman EM, BH-FDR."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eig


def engle_granger_stat(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """OLS cointegration residual + ADF(0) t-statistic (no intercept on residual)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.size != x.size or y.size < 30:
        raise ValueError("Need >= 30 aligned observations")
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    d_resid = np.diff(resid)
    lag = resid[:-1]
    denom = float(lag @ lag)
    if denom <= 1e-18:
        return {"alpha": float(coef[0]), "beta": float(coef[1]), "adf_t": 0.0}
    phi_minus_1 = float((lag @ d_resid) / denom)
    err = d_resid - phi_minus_1 * lag
    s2 = float((err @ err) / max(1, err.size - 1))
    se = float(np.sqrt(s2 / denom))
    t_stat = phi_minus_1 / max(se, 1e-18)
    return {"alpha": float(coef[0]), "beta": float(coef[1]), "adf_t": float(t_stat)}


def johansen_trace_test(data: np.ndarray) -> dict[str, object]:
    """Johansen (1991) trace test for lag-1 VECM on T x k matrix (no external stats dep)."""
    Y = np.asarray(data, dtype=float)
    if Y.ndim != 2 or Y.shape[0] < 30 or Y.shape[1] < 2:
        raise ValueError("data must be T x k with T >= 30 and k >= 2")
    dY = np.diff(Y, axis=0)
    Y_lag = Y[:-1]
    dY -= dY.mean(axis=0, keepdims=True)
    Y_lag -= Y_lag.mean(axis=0, keepdims=True)
    T = float(dY.shape[0])
    S00 = (dY.T @ dY) / T + 1e-12 * np.eye(Y.shape[1])
    S11 = (Y_lag.T @ Y_lag) / T + 1e-12 * np.eye(Y.shape[1])
    S01 = (dY.T @ Y_lag) / T
    M = S01.T @ np.linalg.inv(S00) @ S01
    vals, vecs = eig(np.linalg.inv(S11) @ M)
    lam = np.sort(np.clip(np.real(vals), 0.0, 1.0 - 1e-12))[::-1]
    trace_stats = [-T * float(np.sum(np.log(1.0 - lam[r:]))) for r in range(Y.shape[1])]
    return {"eigenvalues": lam.tolist(), "trace_stats": trace_stats}


def benjamini_hochberg_fdr(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Multiple-testing control via Benjamini-Hochberg FDR."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    passed = [False] * m
    max_k = -1
    for rank, idx in enumerate(order, start=1):
        if p_values[idx] <= (rank / m) * alpha:
            max_k = rank
    if max_k >= 1:
        for rank in range(1, max_k + 1):
            passed[order[rank - 1]] = True
    return passed


def kalman_em_2d(y: np.ndarray, x: np.ndarray, n_iter: int = 8) -> dict[str, float]:
    """Lightweight EM tuning for scalar observation noise R and state drift Q."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    q = 1e-4
    r = max(1e-4, float(np.var(np.diff(y - x))) * 0.5)
    for _ in range(n_iter):
        alpha, beta = 0.0, 1.0
        P = np.eye(2)
        inn2 = []
        step2 = []
        for t in range(y.size):
            prev_b = beta
            P = P + q * np.eye(2)
            H = np.array([1.0, x[t]])
            e = y[t] - (alpha + beta * x[t])
            S = float(H @ P @ H + r)
            K = (P @ H) / S
            alpha += K[0] * e
            beta += K[1] * e
            P = (np.eye(2) - np.outer(K, H)) @ P
            inn2.append(e * e)
            step2.append((beta - prev_b) ** 2)
        r = max(1e-5, float(np.mean(inn2[5:])))
        q = max(1e-6, float(np.mean(step2[5:])))
    return {"q_var": q, "r_var": r, "beta_end": float(beta), "alpha_end": float(alpha)}
