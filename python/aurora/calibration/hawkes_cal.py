"""Univariate exponential-kernel Hawkes calibration (research tooling).

The C++ core (core/stochsim/hawkes.hpp) is the authoritative engine; this module
provides Python-side maximum-likelihood fitting, stability checks, a
time-rescaling goodness-of-fit test, and a Poisson baseline comparison used by
the Phase II validation benchmarks. Marks are supported via a multiplicative
exponential mark kernel (marked vs unmarked comparison).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest


@dataclass(frozen=True)
class HawkesFit:
    mu: float          # baseline intensity
    alpha: float       # excitation coefficient (per unit mark)
    beta: float        # decay rate
    marked: bool
    log_likelihood: float
    aic: float
    branching_ratio: float
    converged: bool
    n_params: int
    gof_ks_stat: float
    gof_ks_pvalue: float
    mean_mark: float
    poisson_log_likelihood: float = 0.0

    def to_dict(self) -> dict[str, float | bool | int]:
        return {
            "mu": self.mu, "alpha": self.alpha, "beta": self.beta,
            "marked": self.marked, "log_likelihood": self.log_likelihood,
            "aic": self.aic, "branching_ratio": self.branching_ratio,
            "converged": self.converged, "n_params": self.n_params,
            "gof_ks_stat": self.gof_ks_stat, "gof_ks_pvalue": self.gof_ks_pvalue,
            "mean_mark": self.mean_mark, "poisson_log_likelihood": self.poisson_log_likelihood,
        }


def _unpack(theta: np.ndarray) -> tuple[float, float, float]:
    mu, alpha, beta = np.exp(theta)
    return float(mu), float(alpha), float(beta)


def hawkes_loglik(
    times: np.ndarray,
    marks: np.ndarray | None,
    mu: float,
    alpha: float,
    beta: float,
) -> float:
    """Log-likelihood of an exponential-kernel Hawkes process on [0, T]."""
    t = np.asarray(times, dtype=float)
    n = t.size
    if n < 3 or t[0] <= 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be sorted, positive-start, strictly increasing")
    T = float(t[-1]) + float(np.median(np.diff(t)))  # include final inter-arrival
    m = np.ones(n) if marks is None else np.asarray(marks, dtype=float)
    if m.size != n or np.any(m <= 0.0):
        raise ValueError("marks must be positive and match times")
    # Recursive excitation sums.
    R = np.empty(n)          # sum_{j<i} m_j exp(-beta (t_i - t_j))
    R[0] = 0.0
    dt = np.diff(t)
    decay = np.exp(-beta * dt)
    for i in range(1, n):
        R[i] = decay[i - 1] * (R[i - 1] + m[i - 1])
    lam = mu + alpha * R
    if np.any(lam <= 0.0):
        return -math.inf
    ll_events = float(np.sum(np.log(lam)))
    # Integral of intensity: mu*T + sum_j alpha*m_j/beta*(1-exp(-beta*(T-t_j))).
    integral = mu * T + float(np.sum(alpha * m / beta * (1.0 - np.exp(-beta * (T - t)))))
    return ll_events - integral


def poisson_loglik(times: np.ndarray) -> float:
    """Homogeneous Poisson baseline (Hawkes with alpha=0)."""
    t = np.asarray(times, dtype=float)
    n = t.size
    T = float(t[-1]) + float(np.median(np.diff(t)))
    mu = n / T
    return float(n * math.log(mu) - mu * T)


def hawkes_loglik_window(
    times: np.ndarray,
    marks: np.ndarray | None,
    mu: float,
    alpha: float,
    beta: float,
    start: int,
) -> float:
    """Log-likelihood of events times[start:] given ALL events as history.

    The excitation recursion runs over the full sorted series (parameters are
    not re-estimated), but only event terms and the integral over
    [times[start-1], times[-1] + median_diff] contribute. Used for honest
    out-of-sample likelihood evaluation.
    """
    t = np.asarray(times, dtype=float)
    n = t.size
    if start < 1 or start >= n:
        raise ValueError("start must be a valid interior event index")
    m = np.ones(n) if marks is None else np.asarray(marks, dtype=float)
    # Excitation recursion over the full series.
    R = np.empty(n)
    R[0] = 0.0
    decay = np.exp(-beta * np.diff(t))
    for i in range(1, n):
        R[i] = decay[i - 1] * (R[i - 1] + m[i - 1])
    lam = mu + alpha * R
    ll_events = float(np.sum(np.log(lam[start:])))
    t0 = float(t[start - 1])
    t_end = float(t[-1]) + float(np.median(np.diff(t)))
    # Integral of lambda over [t0, t_end]: Lambda(t) = mu*t + sum_j a m_j/b (1-exp(-b(t-t_j)))
    def big_lambda(tt: float) -> float:
        past = t < tt
        return mu * tt + float(np.sum(alpha * m[past] / beta * (1.0 - np.exp(-beta * (tt - t[past])))))
    return ll_events - (big_lambda(t_end) - big_lambda(t0))


def poisson_loglik_window(times: np.ndarray, start: int, rate: float | None = None) -> float:
    """Homogeneous Poisson log-likelihood of events times[start:] on [t0, t_end]."""
    t = np.asarray(times, dtype=float)
    if start < 1 or start >= t.size:
        raise ValueError("start must be a valid interior event index")
    t0 = float(t[start - 1])
    t_end = float(t[-1]) + float(np.median(np.diff(t)))
    span = t_end - t0
    seg = t[start:]
    mu = (seg.size / span) if rate is None else float(rate)
    return float(seg.size * math.log(mu) - mu * span)


def _compensated_times(times: np.ndarray, marks: np.ndarray | None, mu: float, alpha: float, beta: float) -> np.ndarray:
    """Time-rescaling: integrated intensity at each event -> Exp(1) spacings."""
    t = np.asarray(times, dtype=float)
    m = np.ones(t.size) if marks is None else np.asarray(marks, dtype=float)
    R = np.empty(t.size)
    R[0] = 0.0
    decay = np.exp(-beta * np.diff(t))
    for i in range(1, t.size):
        R[i] = decay[i - 1] * (R[i - 1] + m[i - 1])
    lam = mu + alpha * R
    # Integral up to each t_i (approximate via cumulative trapezoid of lambda pieces).
    # Exact: Λ(t_i) = mu*t_i + sum_{j<i} alpha*m_j/beta*(1-exp(-beta*(t_i-t_j)))
    out = np.empty(t.size)
    for i in range(t.size):
        past = t[:i]
        mm = m[:i]
        integ = mu * t[i] + float(np.sum(alpha * mm / beta * (1.0 - np.exp(-beta * (t[i] - past))))) if i > 0 else mu * t[i]
        out[i] = integ
    return out


def simulate_hawkes(
    mu: float,
    alpha: float,
    beta: float,
    T: float,
    *,
    mark_mean: float | None = None,
    seed: int = 0,
    max_events: int = 200_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact Ogata-thinning simulation of an exponential-kernel Hawkes process.

    Intensity lam(t) = mu + alpha * sum_j m_j exp(-beta (t - t_j)). Returns
    (times, marks); marks is None for the unmarked process, otherwise iid
    Exp(mark_mean) marks. Stability requires alpha*mark_mean/beta < 1.
    """
    if mu <= 0 or alpha < 0 or beta <= 0 or T <= 0:
        raise ValueError("invalid Hawkes parameters")
    mean_m = 1.0 if mark_mean is None else float(mark_mean)
    if mean_m <= 0 or alpha * mean_m / beta >= 1.0:
        raise ValueError("unstable Hawkes branching ratio")
    rng = np.random.default_rng(seed)
    times: list[float] = []
    marks: list[float] = []
    t = 0.0
    R = 0.0  # sum_j m_j exp(-beta (t - t_j))
    lam = mu
    while t < T and len(times) < max_events:
        # Candidate from Exp(current intensity upper bound); intensity only
        # decays between events, so lam is a valid bound until the next jump.
        t_cand = t - math.log(rng.random()) / lam
        if t_cand > T:
            break
        lam_cand = mu + alpha * R * math.exp(-beta * (t_cand - t))
        if rng.random() < lam_cand / lam:
            m = float(rng.exponential(mean_m)) if mark_mean is not None else 1.0
            times.append(t_cand)
            marks.append(m)
            R = R * math.exp(-beta * (t_cand - t)) + m
            lam = mu + alpha * R
            t = t_cand
        else:
            # Rejected: intensity decayed; update bound at candidate time.
            R = R * math.exp(-beta * (t_cand - t))
            lam = mu + alpha * R
            t = t_cand
    out_marks = np.asarray(marks) if mark_mean is not None else None
    return np.asarray(times), out_marks


def fit_hawkes(
    times: np.ndarray | list[float],
    marks: np.ndarray | list[float] | None = None,
    *,
    marked: bool = False,
    maxiter: int = 500,
) -> HawkesFit:
    """MLE fit of the exponential-kernel Hawkes model with stability constraint.

    Stability requires branching ratio alpha*E[mark]/beta < 1; the optimizer is
    penalized outside this region. marked=True uses provided positive marks.
    """
    t = np.sort(np.asarray(times, dtype=float))
    if marks is not None and not marked:
        raise ValueError("marks supplied but marked=False")
    if marked and marks is None:
        raise ValueError("marked=True requires marks")
    # Align marks with sorted event times.
    m = None
    if marks is not None:
        order = np.argsort(np.asarray(times, dtype=float))
        t = np.asarray(times, dtype=float)[order]
        m = np.asarray(marks, dtype=float)[order]
    mean_mark = float(np.mean(m)) if m is not None else 1.0

    def objective(theta: np.ndarray) -> float:
        mu, alpha, beta = _unpack(theta)
        br = alpha * mean_mark / beta
        penalty = 0.0
        if br >= 0.995:
            penalty += 1e6 * (br - 0.995) ** 2 + 1e4 * (br - 0.995)
        ll = hawkes_loglik(t, m, mu, alpha, beta)
        return -ll + penalty if math.isfinite(ll) else 1e12 + penalty

    rate = t.size / (t[-1] - t[0] + 1e-9)
    x0 = np.log([max(rate * 0.5, 1e-6), rate * 0.3, rate * 2.0])
    res = minimize(objective, x0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-7, "fatol": 1e-7})
    mu, alpha, beta = _unpack(res.x)
    ll = hawkes_loglik(t, m, mu, alpha, beta)
    n_params = 3
    aic = 2.0 * n_params - 2.0 * ll
    br = alpha * mean_mark / beta
    # Goodness of fit via time-rescaling KS test against Exp(1).
    try:
        comp = _compensated_times(t, m, mu, alpha, beta)
        spacings = np.diff(comp)
        ks = kstest(spacings, "expon").statistic
        ks_p = float(kstest(spacings, "expon").pvalue)
    except Exception:
        ks, ks_p = math.nan, math.nan
    poisson_ll = poisson_loglik(t)
    return HawkesFit(
        mu=mu, alpha=alpha, beta=beta, marked=marked,
        log_likelihood=float(ll), aic=float(aic),
        branching_ratio=float(br), converged=bool(res.success),
        n_params=n_params, gof_ks_stat=float(ks), gof_ks_pvalue=float(ks_p),
        mean_mark=mean_mark, poisson_log_likelihood=float(poisson_ll),
    )
