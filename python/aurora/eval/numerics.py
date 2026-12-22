"""Numerical audit utilities: finite-difference gradients, conditioning and
convergence diagnostics, and compensated (Kahan) summation."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def central_difference_gradient(
    f: Callable[[np.ndarray], float],
    x: np.ndarray | Sequence[float],
    *,
    rel_step: float = 1e-6,
) -> np.ndarray:
    """Central-difference gradient of scalar f at x with per-coordinate steps."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1 or x_arr.size == 0 or not np.all(np.isfinite(x_arr)):
        raise ValueError("x must be a finite non-empty 1-D vector")
    grad = np.empty_like(x_arr)
    for i in range(x_arr.size):
        h = rel_step * max(1.0, abs(x_arr[i]))
        xp = x_arr.copy(); xp[i] += h
        xm = x_arr.copy(); xm[i] -= h
        grad[i] = (float(f(xp)) - float(f(xm))) / (2.0 * h)
    return grad


def gradient_check(
    f: Callable[[np.ndarray], float],
    analytic_grad: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray | Sequence[float],
    *,
    rel_step: float = 1e-6,
    tol: float = 1e-5,
) -> dict[str, float | bool]:
    """Compare analytic gradient to central differences; returns error metrics."""
    x_arr = np.asarray(x, dtype=float)
    fd = central_difference_gradient(f, x_arr, rel_step=rel_step)
    an = np.asarray(analytic_grad(x_arr), dtype=float)
    if an.shape != fd.shape:
        raise ValueError("analytic gradient shape mismatch")
    abs_err = np.abs(fd - an)
    denom = np.maximum(1.0, np.abs(an))
    rel_err = abs_err / denom
    return {
        "max_abs_error": float(np.max(abs_err)),
        "max_rel_error": float(np.max(rel_err)),
        "mean_rel_error": float(np.mean(rel_err)),
        "passed": bool(np.max(rel_err) <= tol),
        "tol": float(tol),
    }


def condition_number(A: np.ndarray | Sequence[Sequence[float]]) -> float:
    """2-norm condition number via SVD; warns implicitly by returning inf on singular input."""
    M = np.asarray(A, dtype=float)
    if M.ndim != 2:
        raise ValueError("matrix must be 2-D")
    sv = np.linalg.svd(M, compute_uv=False)
    if sv.size == 0 or sv[-1] <= 0.0:
        return math.inf
    return float(sv[0] / sv[-1])


def convergence_order(
    errors: Sequence[float],
    steps: Sequence[float],
) -> float:
    """Estimate empirical convergence order p from error ~ C*h^p via log-log regression."""
    e = np.asarray(errors, dtype=float)
    h = np.asarray(steps, dtype=float)
    if e.ndim != 1 or h.ndim != 1 or e.size != h.size or e.size < 2:
        raise ValueError("errors and steps must be equal-length series with >= 2 points")
    if np.any(e <= 0.0) or np.any(h <= 0.0):
        raise ValueError("errors and steps must be positive")
    slope = float(np.polyfit(np.log(h), np.log(e), 1)[0])
    return slope


def kahan_sum(values: Sequence[float] | np.ndarray) -> float:
    """Compensated (Kahan) summation; more accurate than naive sum for long series."""
    total = 0.0
    comp = 0.0
    for v in values:
        y = float(v) - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total


def kahan_mean(values: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("empty input")
    return kahan_sum(arr) / float(arr.size)


def logsumexp_stable(x: np.ndarray | Sequence[float]) -> float:
    """Numerically stable log(sum(exp(x))) avoiding overflow."""
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return -math.inf
    m = float(np.max(arr))
    if not math.isfinite(m):
        raise ValueError("input must be finite")
    return m + math.log(float(np.sum(np.exp(arr - m))))


def relative_error(a: float, b: float) -> float:
    """Symmetric relative error |a-b| / max(|a|,|b|,tiny)."""
    return abs(a - b) / max(abs(a), abs(b), 1e-300)
