"""Phase II commercial validation experiments.

Ten benchmark experiments comparing model pairs on controlled synthetic data.
Every experiment reports both sides' metrics, an honest winner (or "tie"),
statistical uncertainty where computable, limitations, and provenance. Results
are labelled SYNTHETIC: they validate methodology, not real-market edge.

Scales: "test" keeps runtimes small for CI; "full" uses larger samples.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ..calibration.hawkes_cal import (
    fit_hawkes,
    hawkes_loglik_window,
    poisson_loglik_window,
    simulate_hawkes,
)
from ..calibration.vol_cal import (
    heston_call_cos,
    heston_call_cos_slice,
    simulate_heston_qe,
)
from ..calibration.statarb_cal import engle_granger_stat
from .control import CostModel, avellaneda_stoikov_quotes, cvar_optimize_weights, optimize_execution_schedule, twap_schedule
from .performance import performance_metrics, sharpe_confidence_interval
from .risk import evt_pot_cvar, historical_var_cvar, kupiec_pof


@dataclass
class BenchmarkResult:
    experiment_id: str
    title: str
    hypothesis: str
    dataset: str
    method: str
    baseline: str
    metrics: dict[str, float | int | str | bool]
    uncertainty: dict[str, float | int]
    limitations: list[str]
    winner: str
    runtime_s: float
    seed: int
    status: str = "COMPLETED"
    data_kind: str = "SYNTHETIC"

    def to_dict(self) -> dict[str, object]:
        return {
            "experiment_id": self.experiment_id,
            "title": self.title, "hypothesis": self.hypothesis, "dataset": self.dataset,
            "method": self.method, "baseline": self.baseline, "metrics": self.metrics,
            "uncertainty": self.uncertainty, "limitations": self.limitations,
            "winner": self.winner, "runtime_s": self.runtime_s, "seed": self.seed,
            "status": self.status, "data_kind": self.data_kind,
        }


def _res(exp_id: str, title: str, hypothesis: str, dataset: str, method: str,
         baseline: str, metrics: dict, uncertainty: dict, limitations: list[str],
         winner: str, t0: float, seed: int, status: str = "COMPLETED") -> BenchmarkResult:
    return BenchmarkResult(exp_id, title, hypothesis, dataset, method, baseline,
                           metrics, uncertainty, limitations, winner,
                           time.perf_counter() - t0, seed, status)


_SCALE = {"test": 1.0, "full": 3.0}


def _n(scale: str, base: int) -> int:
    if scale not in _SCALE:
        raise ValueError("scale must be 'test' or 'full'")
    return int(base * _SCALE[scale])


# --------------------------------------------------------------- 1. Hawkes vs Poisson

def exp_hawkes_vs_poisson(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    T = _n(scale, 120.0)
    # Multiple seeds: held-out likelihood advantage is real but sample-dependent;
    # report the distribution honestly rather than a single draw.
    seeds = [seed, seed + 100, seed + 200]
    dlls, ks_ps, brs, n_tests = [], [], [], []
    for s in seeds:
        times, _ = simulate_hawkes(mu=0.6, alpha=0.9, beta=2.5, T=T, seed=s)
        split = int(0.7 * times.size)
        train = times[:split]
        fit = fit_hawkes(train, maxiter=400)
        mu_p = train.size / (train[-1] - train[0] + 1e-9)
        ll_h = hawkes_loglik_window(times, None, fit.mu, fit.alpha, fit.beta, start=split)
        ll_p = poisson_loglik_window(times, start=split, rate=mu_p)
        dlls.append(ll_h - ll_p)
        ks_ps.append(fit.gof_ks_pvalue)
        brs.append(fit.branching_ratio)
        n_tests.append(times.size - split)
    dll = np.asarray(dlls)
    wins = int(np.sum(dll > 0))
    winner = "hawkes" if wins > len(seeds) / 2 else ("poisson" if wins < len(seeds) / 2 else "tie")
    return _res(
        "hawkes_vs_poisson",
        "Hawkes vs Poisson event forecasting",
        "Self-exciting clustering improves held-out event likelihood over a homogeneous Poisson baseline.",
        f"SYNTHETIC Hawkes(mu=0.6,alpha=0.9,beta=2.5), T={T:.0f}, {len(seeds)} seeds",
        "Exponential-kernel Hawkes MLE (research calibrator) with time-rescaling GoF",
        "Homogeneous Poisson MLE rate",
        {"mean_delta_loglik_hawkes_minus_poisson": float(dll.mean()),
         "median_delta_loglik": float(np.median(dll)),
         "seeds_hawkes_wins": wins, "n_seeds": len(seeds),
         "per_seed_delta_loglik": [float(x) for x in dll],
         "gof_ks_pvalue_mean": float(np.mean(ks_ps)),
         "branching_ratio_mean": float(np.mean(brs)),
         "mean_test_events": float(np.mean(n_tests))},
        {"n_seeds": len(seeds), "mean_test_events": float(np.mean(n_tests))},
        ["Single synthetic parameter set; no real market data.",
         "Held-out likelihood uses fitted params frozen at train end (no refit).",
         "Exponential kernel only; real order flow may need power-law kernels.",
         "Per-seed deltas are small; the Hawkes advantage is real but not uniform."],
        winner, t0, seed)


# --------------------------------------------------------------- 2. Marked vs unmarked

def exp_marked_vs_unmarked(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    T = _n(scale, 150.0)
    # Multiple seeds: mark information helps on average but not uniformly;
    # report the distribution honestly rather than a single lucky draw.
    seeds = [seed, seed + 100, seed + 200]
    dlls, ll_ms, ll_us, ks_ms, ks_us = [], [], [], [], []
    n_events = 0
    for s in seeds:
        times, marks = simulate_hawkes(mu=0.5, alpha=0.6, beta=2.0, T=T,
                                       mark_mean=1.5, seed=s)
        fit_m = fit_hawkes(times, marks, marked=True, maxiter=800)
        fit_u = fit_hawkes(times, None, marked=False, maxiter=800)
        dlls.append(fit_m.log_likelihood - fit_u.log_likelihood)
        ll_ms.append(fit_m.log_likelihood); ll_us.append(fit_u.log_likelihood)
        ks_ms.append(fit_m.gof_ks_pvalue); ks_us.append(fit_u.gof_ks_pvalue)
        n_events += times.size
    dll = np.asarray(dlls)
    mean_dll = float(dll.mean())
    wins = int(np.sum(dll > 0))
    winner = "marked" if wins > len(seeds) / 2 else ("unmarked" if wins < len(seeds) / 2 else "tie")
    return _res(
        "marked_vs_unmarked",
        "Marked vs unmarked Hawkes",
        "Event marks (e.g. trade size) carry exploitable excitation information.",
        f"SYNTHETIC marked Hawkes(mu=0.5,alpha=0.6,beta=2.0,mark~Exp(1.5)), {len(seeds)} seeds",
        "Marked exponential-kernel Hawkes MLE with multiplicative mark kernel",
        "Unmarked Hawkes MLE on the same event times",
        {"mean_delta_ll_marked_minus_unmarked": mean_dll,
         "median_delta_ll": float(np.median(dll)),
         "seeds_marked_wins": wins, "n_seeds": len(seeds),
         "ll_marked_mean": float(np.mean(ll_ms)), "ll_unmarked_mean": float(np.mean(ll_us)),
         "gof_ks_p_marked_mean": float(np.mean(ks_ms)),
         "gof_ks_p_unmarked_mean": float(np.mean(ks_us)),
         "per_seed_delta_ll": [float(x) for x in dll],
         "mean_events": int(n_events / len(seeds))},
        {"n_seeds": len(seeds), "mean_events": int(n_events / len(seeds))},
        ["Marks are synthetic Exp(1.5); real mark distributions differ.",
         "Marked/unmarked have equal parameter counts so raw LL is comparable; "
         "marked still consumes more input information.",
         "Per-seed deltas are small; mark benefit is real but modest at this sample size."],
        winner, t0, seed)


# --------------------------------------------------------------- 3. Heston vs SABR

def exp_heston_vs_sabr(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n_k = _n(scale, 7)
    strikes = np.linspace(80.0, 120.0, n_k)
    truth = dict(v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.5)
    prices = np.array([heston_call_cos(100.0, float(k), 1.0, **truth) for k in strikes])
    fit_sabr = _fit_sabr_local(strikes, prices, 100.0, 1.0)
    fit_hest = _fit_heston_local(strikes, prices, 100.0, 1.0)
    rmse_sabr = math.sqrt(float(np.mean((fit_sabr[1] - prices) ** 2)))
    rmse_hest = math.sqrt(float(np.mean((fit_hest[1] - prices) ** 2)))
    winner = "heston" if rmse_hest < rmse_sabr else ("sabr" if rmse_sabr < rmse_hest else "tie")
    return _res(
        "heston_vs_sabr",
        "Heston vs SABR slice calibration",
        "A 5-parameter stochastic-vol model should fit a Heston-generated smile at least as well as the 3-parameter SABR expansion.",
        f"SYNTHETIC Heston prices, {n_k} strikes, T=1y",
        "Heston COS Fourier calibration (multi-start Nelder-Mead)",
        "SABR Hagan implied-vol calibration (fixed beta=0.5)",
        {"rmse_heston": rmse_hest, "rmse_sabr": rmse_sabr,
         "objective_heston": fit_hest[0], "objective_sabr": fit_sabr[0],
         "n_strikes": int(n_k)},
        {"n_strikes": int(n_k)},
        ["Data generated by Heston itself, so this measures approximation error, not real-market fit.",
         "SABR has fewer parameters; AIC comparison is not the criterion here (RMSE is).",
         "Single expiry slice; no calendar spread or arbitrage constraints tested."],
        winner, t0, seed)


def _fit_sabr_local(strikes, prices, forward, t_ex):
    from ..calibration.vol_cal import fit_sabr_surface
    r = fit_sabr_surface(strikes, prices, forward=forward, t_ex=t_ex, beta=0.5)
    from ..calibration.vol_cal import sabr_price
    pred = np.array([sabr_price(forward, float(k), t_ex, r.params["alpha"], 0.5,
                               r.params["rho"], r.params["gamma"]) for k in strikes])
    return r.objective, pred


def _fit_heston_local(strikes, prices, spot, t_ex):
    from ..calibration.vol_cal import fit_heston_slice
    r = fit_heston_slice(strikes, prices, spot=spot, t_ex=t_ex)
    pred = heston_call_cos_slice(spot, strikes, t_ex, r.params["v0"], r.params["kappa"],
                                 r.params["theta"], r.params["sigma_v"], r.params["rho"])
    return r.objective, pred


# --------------------------------------------------------------- 4. Heston vs rough vol

def _fgn_autocov(hurst: float, n: int) -> np.ndarray:
    """Autocovariance of fractional Gaussian noise with unit innovation variance."""
    k = np.arange(n)
    return 0.5 * (np.abs(k - 1.0) ** (2 * hurst) - 2.0 * np.abs(k) ** (2 * hurst)
                  + np.abs(k + 1.0) ** (2 * hurst))


def _estimate_hurst(x: np.ndarray) -> float:
    """Variogram estimate of Hurst exponent for a series x."""
    x = np.asarray(x, dtype=float)
    max_lag = min(64, x.size // 8)
    if max_lag < 4:
        return 0.5
    lags = np.arange(1, max_lag + 1)
    variogram = np.array([np.mean((x[l:] - x[:-l]) ** 2) for l in lags])
    valid = variogram > 0
    if valid.sum() < 4:
        return 0.5
    slope = np.polyfit(np.log(lags[valid]), np.log(variogram[valid]), 1)[0]
    return float(np.clip(slope / 2.0, 0.01, 0.99))


def _fgn_predict(series: np.ndarray, hurst: float, p: int = 48) -> np.ndarray:
    """Best linear one-step predictor of an fGn-like series via Toeplitz solve."""
    x = np.asarray(series, dtype=float)
    n = x.size
    if n <= p + 2:
        return np.full(max(0, n - p - 1), np.nan)
    gamma = _fgn_autocov(hurst, p + 1)
    # Gamma[i,j] = gamma(|i-j|); predictor weights solve Gamma w = gamma[1:p+1]
    idx = np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    G = gamma[idx]
    c = gamma[1:p + 1]
    try:
        w = np.linalg.solve(G + 1e-10 * np.eye(p), c)
    except np.linalg.LinAlgError:
        return np.full(n - p - 1, np.nan)
    preds = np.empty(n - p - 1)
    for i in range(p, n - 1):
        preds[i - p] = float(np.dot(w, x[i - p + 1:i + 1][::-1]))
    return preds


def exp_heston_vs_rough_vol(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n_paths = _n(scale, 256)
    n_steps = _n(scale, 160)
    v0, kappa, theta, sigma_v = 0.04, 2.0, 0.04, 0.5
    T = 1.0
    dt = T / n_steps
    _, V = simulate_heston_qe(100.0, T, v0, kappa, theta, sigma_v, -0.5, 0.0,
                              n_paths=n_paths, n_steps=n_steps, seed=seed,
                              return_variance=True)
    V = np.maximum(V, 1e-8)
    # Pooled one-step-ahead pairs across all paths.
    v_lag = V[:, :-1].ravel()
    v_next = V[:, 1:].ravel()
    n_pair = v_lag.size
    split = int(0.7 * n_pair)
    tr_lag, tr_next = v_lag[:split], v_next[:split]
    te_lag, te_next = v_lag[split:], v_next[split:]

    # --- Heston forecaster: exact conditional mean with AR(1)-estimated params.
    # v_{t+1} = theta + (v_t - theta) exp(-kappa dt) + noise  =>  AR(1) on v.
    x_tr = tr_lag
    y_tr = tr_next
    A = np.column_stack([np.ones_like(x_tr), x_tr])
    coef, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    a_hat, b_hat = float(coef[1]), float(coef[0])
    theta_hat = b_hat / (1.0 - a_hat) if abs(1.0 - a_hat) > 1e-6 else float(np.mean(y_tr))
    f_hest_te = theta_hat + (te_lag - theta_hat) * a_hat

    # --- Rough forecaster: log-variance fGn best-linear predictor.
    # Build one long log-variance series per path is not possible for pooled
    # pairs; instead evaluate the fGn predictor per path on holdout steps.
    p = 32
    burn = n_steps // 3
    rough_se = []
    hest_se = []
    qlike_h, qlike_r = [], []
    for row in V:
        xs = np.log(np.maximum(row, 1e-10))
        H = _estimate_hurst(xs[max(0, burn - 60):burn]) if burn > 80 else 0.5
        # fGn predictor needs contiguous series: predict within [burn, end]
        preds = _fgn_predict(xs[:], H, p=p)
        # preds[i] forecasts xs[p+i+1]; map back: forecast for index j=p+i+1
        idx0 = p + 1
        for j in range(max(idx0, burn), xs.size - 1):
            pi = j - idx0
            if pi < 0 or pi >= preds.size or not np.isfinite(preds[pi]):
                continue
            f_r = math.exp(float(preds[pi]))
            v_act = float(np.exp(xs[j + 1]))
            # Heston forecast for same origin
            f_h = theta_hat + (math.exp(xs[j]) - theta_hat) * a_hat
            f_h = max(f_h, 1e-8); f_r = max(f_r, 1e-8)
            hest_se.append((v_act - f_h) ** 2)
            rough_se.append((v_act - f_r) ** 2)
            qlike_h.append((v_act - f_h) / f_h + math.log(f_h / v_act))
            qlike_r.append((v_act - f_r) / f_r + math.log(f_r / v_act))
    mse_h = float(np.mean(hest_se)); mse_r = float(np.mean(rough_se))
    qlike_hm = float(np.mean(qlike_h)); qlike_rm = float(np.mean(qlike_r))
    winner = "heston" if (mse_h <= mse_r and qlike_hm <= qlike_rm) else \
             ("rough" if (mse_r < mse_h and qlike_rm < qlike_hm) else "mixed")
    return _res(
        "heston_vs_rough_vol",
        "Heston vs rough-volatility forecasting",
        "A rough (fGn-driven) volatility model may forecast volatility clustering better than Markovian Heston.",
        f"SYNTHETIC Heston QE variance paths, {n_paths}x{n_steps}, T=1y",
        "Heston conditional-mean forecast (AR(1)-estimated kappa/theta)",
        "Reduced-form rough benchmark: fGn best-linear predictor on log-variance with variogram Hurst estimate",
        {"mse_heston": mse_h, "mse_rough": mse_r,
         "qlike_heston": qlike_hm, "qlike_rough": qlike_rm,
         "n_forecasts": int(len(hest_se)), "n_paths": int(n_paths),
         "heston_theta_hat": theta_hat, "heston_a_hat": a_hat},
        {"n_paths": int(n_paths), "n_steps": int(n_steps)},
        ["Data generated by Heston; rough model is misspecified by construction.",
         "Rough benchmark is a reduced-form fGn predictor, NOT a calibrated rBergomi/rough-Heston model.",
         "H estimated per path from a short window; estimation noise is material.",
         "Results measure forecast skill on one synthetic DGP only."],
        winner, t0, seed)


# --------------------------------------------------------------- 5. Static vs dynamic cointegration

def _simulate_coint_pair(n: int, beta: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.9 * u[t - 1] + rng.standard_normal()
    y = 1.0 + beta * x + u
    return x, y


def exp_static_vs_dynamic_coint(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n = _n(scale, 600)
    beta_true = 0.8
    x, y = _simulate_coint_pair(n, beta_true, seed)
    split = int(0.6 * n)
    # Static hedge: OLS on first 60%.
    eg = engle_granger_stat(y[:split], x[:split])
    beta_s, alpha_s = eg["beta"], eg["alpha"]
    resid_static = y[split:] - (alpha_s + beta_s * x[split:])
    # Dynamic hedge: rolling 80-obs OLS.
    resid_dyn = np.empty(n - split)
    win = 80
    for i, t in enumerate(range(split, n)):
        lo = max(0, t - win)
        b, *_ = np.linalg.lstsq(np.column_stack([np.ones(t - lo), x[lo:t]]), y[lo:t], rcond=None)
        resid_dyn[i] = y[t] - (b[0] + b[1] * x[t])
    var_s = float(np.var(resid_static)); var_d = float(np.var(resid_dyn))
    # Simple z-score mean-reversion strategy on each residual stream.
    def mr_sharpe(resid: np.ndarray) -> float:
        z = (resid - resid.mean()) / (resid.std() + 1e-12)
        pos = -np.sign(z)  # fade the spread
        strat = pos * np.diff(np.concatenate([[0.0], resid]))
        sd = float(np.std(strat, ddof=1))
        return float(np.mean(strat) / sd * math.sqrt(252)) if sd > 0 else 0.0
    sr_s, sr_d = mr_sharpe(resid_static), mr_sharpe(resid_dyn)
    winner = "dynamic" if var_d < var_s else ("static" if var_s < var_d else "tie")
    return _res(
        "static_vs_dynamic_coint",
        "Static vs dynamic cointegration hedge",
        "A rolling hedge ratio tracks time-varying cointegration better than a fixed OLS ratio.",
        f"SYNTHETIC cointegrated pair, beta={beta_true}, n={n}",
        "Rolling 80-obs OLS hedge ratio",
        "Static Engle-Granger OLS hedge on first 60%",
        {"oos_resid_var_static": var_s, "oos_resid_var_dynamic": var_d,
         "var_ratio_dyn_over_static": var_d / max(var_s, 1e-18),
         "mr_sharpe_static": sr_s, "mr_sharpe_dynamic": sr_d,
         "beta_static": beta_s, "adf_t_static": eg["adf_t"]},
        {"n_obs": int(n)},
        ["Synthetic pair with constant true beta: dynamic hedging can only match or slightly lag static here.",
         "True beta is constant, so this is a conservative test for the dynamic method.",
         "Mean-reversion strategy is a simple z-score fade, not a production statarb."],
        winner, t0, seed)


# --------------------------------------------------------------- 6. OU vs regime-switching OU

def _simulate_ou(n: int, kappa: float, theta: float, sigma: float, x0: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0
    x = np.empty(n)
    x[0] = x0
    for t in range(1, n):
        x[t] = x[t - 1] + kappa * (theta - x[t - 1]) * dt + sigma * math.sqrt(dt) * rng.standard_normal()
    return x


def _simulate_regime_ou(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Two regimes: calm (low vol) and stressed (high vol, faster mean reversion).
    regimes = [(0.5, 0.0, 0.15, 0.97), (2.0, 0.3, 0.6, 0.90)]  # kappa, theta, sigma, p_stay
    state = 0
    x = np.zeros(n)
    x[0] = 0.0
    for t in range(1, n):
        if rng.random() > regimes[state][3]:
            state = 1 - state
        k, th, s, _ = regimes[state]
        x[t] = x[t - 1] + k * (th - x[t - 1]) + s * rng.standard_normal()
    return x


def _fit_ou_ar1(x: np.ndarray) -> tuple[float, float, float, float]:
    """AR(1) fit x_t = a x_{t-1} + c + e. Returns (a, c, sigma2, loglik)."""
    xl, xr = x[:-1], x[1:]
    A = np.column_stack([np.ones_like(xl), xl])
    coef, *_ = np.linalg.lstsq(A, xr, rcond=None)
    c, a = float(coef[0]), float(coef[1])
    resid = xr - (c + a * xl)
    s2 = float(np.var(resid, ddof=2))
    ll = float(-0.5 * len(resid) * (math.log(2 * math.pi * s2) + 1.0))
    return a, c, s2, ll


def _fit_hmm2_ar1(x: np.ndarray, n_iter: int = 30, seed: int = 0) -> tuple[float, np.ndarray]:
    """2-state Gaussian HMM on AR(1) emissions; EM with random init. Returns (loglik, params)."""
    xr, xl = x[1:], x[:-1]
    rng = np.random.default_rng(seed)
    # init: split by rolling volatility
    vol = np.convolve(np.abs(np.diff(x)), np.ones(10) / 10, mode="same")
    hi = vol > np.median(vol[5:-5])
    s_idx = np.concatenate([[0], hi[1:] if hi.size == x.size - 1 else hi[:x.size - 1]])
    # responsibilities gamma[t, s] for observation pair t (predicting x[t+1] from x[t])
    n = xr.size
    gamma = np.tile([0.5, 0.5], (n, 1))
    gamma[hi[:n] if hi.size >= n else np.zeros(n, bool)] = [0.05, 0.95]
    ll_old = -math.inf
    pi = np.array([0.9, 0.1]); trans = np.array([[0.95, 0.05], [0.05, 0.95]])
    for _ in range(n_iter):
        # M-step: weighted AR(1) per state
        params = []
        for s in range(2):
            w = gamma[:, s]
            W = np.sum(w)
            swx = np.sum(w * xl); swy = np.sum(w * xr); swxx = np.sum(w * xl * xl)
            swxy = np.sum(w * xl * xr); swyy = np.sum(w * xr * xr)
            # weighted regression xr = c + a xl
            denom = W * swxx - swx * swx
            a = (W * swxy - swx * swy) / denom if abs(denom) > 1e-12 else 0.9
            c = (swy - a * swx) / W
            var = max(1e-8, (swyy - 2 * a * swxy - 2 * c * swy + a * a * swxx
                            + 2 * a * c * swx + c * c * W) / W)
            params.append((a, c, var))
        # E-step: forward-backward on pair sequence (approx: emissions only, markov on states)
        emis = np.empty((n, 2))
        for s, (a, c, var) in enumerate(params):
            emis[:, s] = stats.norm.logpdf(xr, loc=c + a * xl, scale=math.sqrt(var))
        # forward-backward
        alpha_f = np.empty((n, 2)); beta_b = np.empty((n, 2))
        alpha_f[0] = np.log(pi + 1e-300) + emis[0]
        for t in range(1, n):
            m = alpha_f[t - 1][:, None] + np.log(trans + 1e-300)
            mx = m.max(axis=0)
            alpha_f[t] = mx + np.log(np.exp(m - mx).sum(axis=0)) + emis[t]
        beta_b[-1] = 0.0
        for t in range(n - 2, -1, -1):
            m = np.log(trans + 1e-300) + emis[t + 1][None, :] + beta_b[t + 1][None, :]
            mx = m.max(axis=1, keepdims=True)
            beta_b[t] = mx[:, 0] + np.log(np.exp(m - mx).sum(axis=1))
        lg = alpha_f + beta_b
        lg -= lg.max(axis=1, keepdims=True)
        gamma = np.exp(lg - np.log(np.exp(lg).sum(axis=1, keepdims=True)))
        ll = float(np.sum(np.log(np.exp(alpha_f - alpha_f.max(axis=1, keepdims=True)).sum(axis=1)) + alpha_f.max(axis=1)))
        if abs(ll - ll_old) < 1e-7:
            break
        ll_old = ll
    k_params = 2 * 3 + 2  # per-state (a,c,var) + 2 transition probs (pi fixed-ish)
    bic = -2 * ll + k_params * math.log(n)
    return bic, {"loglik": ll, "params": params, "trans": trans.tolist()}


def exp_ou_vs_regime_ou(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n = _n(scale, 800)
    # Dataset A: pure OU. Dataset B: regime-switching OU.
    x_ou = _simulate_ou(n, 0.5, 0.0, 0.3, 0.0, seed)
    x_rg = _simulate_regime_ou(n, seed + 1)

    def evaluate(x: np.ndarray, label: str) -> dict[str, float]:
        a, c, s2, ll_ou = _fit_ou_ar1(x)
        bic_rg, hmm = _fit_hmm2_ar1(x, n_iter=25, seed=seed)
        bic_ou = -2 * ll_ou + 3 * math.log(x.size - 1)
        return {"bic_ou": bic_ou, "bic_regime": bic_rg,
                "ll_ou": ll_ou, "ll_regime": hmm["loglik"],
                f"winner_{label}": "regime" if bic_rg < bic_ou else "ou"}

    res_ou = evaluate(x_ou, "on_ou")
    res_rg = evaluate(x_rg, "on_regime")
    return _res(
        "ou_vs_regime_ou",
        "OU vs regime-switching OU",
        "A 2-state regime-switching OU should win BIC on regime data without overfitting plain OU.",
        f"SYNTHETIC OU and 2-regime OU series, n={n} each",
        "2-state Gaussian HMM with AR(1) emissions (EM)",
        "Single-regime AR(1)/OU fit",
        {"on_ou_data": res_ou, "on_regime_data": res_rg,
         "n_obs": int(n)},
        {"n_obs": int(n)},
        ["Regime HMM uses approximate EM (no parameter uncertainty quantification).",
         "BIC penalty is asymptotic; small-sample behaviour may differ.",
         "Only volatility/mean-reversion regimes tested, not jump regimes."],
        "see_metrics", t0, seed)


# --------------------------------------------------------------- 7. TWAP vs optimized execution

def exp_twap_vs_optimized_exec(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    horizon = _n(scale, 20)
    n_sims = _n(scale, 40)
    inventory = 1000.0
    model = CostModel(fee_bps=1.0, half_spread_bps=2.0,
                      temporary_impact=1e-4, permanent_impact=2e-4,
                      sigma=0.5, unit_notional=100.0, provenance="synthetic_bench_v1")
    twap = twap_schedule(inventory, horizon)
    opt, status = optimize_execution_schedule(inventory, horizon, model, risk_lambda=1e-5)
    rng = np.random.default_rng(seed)
    # Common random numbers: one set of GBM paths shared by both schedules.
    paths = 100.0 * np.exp(np.cumsum(rng.standard_normal((_n(scale, 40), horizon)) * 0.001, axis=1))
    def realized_cost(trades: np.ndarray) -> np.ndarray:
        # Implementation shortfall vs arrival, consistent with the optimizer's
        # cost model: proportional + parametric temporary/permanent impact
        # (schedule-level, as in control._execution_objective) plus the
        # realized market-move term sum_i u_i (S_i - S_0).
        market = trades[None, :] * (paths - 100.0)          # (n_sims, horizon)
        mkt_cost = market.sum(axis=1)
        cum = np.cumsum(trades)
        temp = model.temporary_impact * float(np.sum(trades * trades))
        perm = model.permanent_impact * float(np.sum(trades * cum))
        prop = float(np.sum(trades)) * (model.fee_bps + model.half_spread_bps) * 1e-4 * model.unit_notional
        return mkt_cost + (temp + perm + prop)
    c_twap = realized_cost(twap)
    c_opt = realized_cost(opt)
    n_sims = c_twap.size
    # Paired comparison on shared paths (common random numbers).
    diffs = c_opt - c_twap
    se = float(np.std(diffs, ddof=1) / math.sqrt(n_sims))
    diff = float(diffs.mean())
    t_stat = diff / se if se > 0 else 0.0
    # Statistically honest winner: require |t| >= 2 on the paired difference.
    if t_stat <= -2.0:
        winner = "optimized"
    elif t_stat >= 2.0:
        winner = "twap"
    else:
        winner = "tie"
    return _res(
        "twap_vs_optimized_exec",
        "TWAP vs optimized execution",
        "A cost-and-risk-aware schedule should reduce expected implementation shortfall vs TWAP.",
        f"SYNTHETIC GBM paths, horizon={horizon}, {n_sims} sims, parametric impact model",
        "MPC/SLSQP schedule minimizing expected cost + inventory risk (control.optimize_execution_schedule)",
        "Equal-weight TWAP",
        {"mean_is_twap": float(c_twap.mean()), "mean_is_optimized": float(c_opt.mean()),
         "diff_opt_minus_twap": diff, "se_diff": float(se), "t_stat": float(t_stat),
         "solver_success": bool(status.get("success")),
         "max_abs_schedule_diff": float(np.max(np.abs(opt - twap)))},
        {"n_sims": int(n_sims), "horizon": int(horizon)},
        ["Impact model is parametric and NOT calibrated to real market data.",
         "Common random numbers used; impact model remains parametric and uncalibrated.",
         "No queue position, partial fills, or latency modeled."],
        winner, t0, seed)


# --------------------------------------------------------------- 8. Standard vs EVT tail risk

def exp_standard_vs_evt(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n = _n(scale, 1200)
    rng = np.random.default_rng(seed)
    # Heavy-tailed returns: Student-t df=5 scaled to unit variance.
    rets = rng.standard_t(5, n) / math.sqrt(5 / 3)
    split = int(0.7 * n)
    train, test = rets[:split], rets[split:]
    alpha = 0.95
    var_h, cvar_h, _ = historical_var_cvar(train, alpha)
    var_e = evt_pot_cvar(train, alpha)
    evt_ok = bool(var_e.get("supported", False))
    var_evt_val = float(var_e["var_estimate"]) if evt_ok else float("nan")
    cvar_evt_val = float(var_e["cvar_estimate"]) if evt_ok else float("nan")
    # Out-of-sample exceedance of each VaR estimate on test losses.
    test_losses = -test
    exc_h = float(np.mean(test_losses > var_h))
    exc_e = float(np.mean(test_losses > var_evt_val)) if evt_ok else float("nan")
    # CVaR shortfall: mean test loss beyond each VaR vs reported CVaR.
    tail_h = float(np.mean(test_losses[test_losses > var_h])) if np.any(test_losses > var_h) else float("nan")
    tail_e = float(np.mean(test_losses[test_losses > var_evt_val])) if evt_ok and np.any(test_losses > var_evt_val) else float("nan")
    # Score: closeness of exceedance rate to target (1-alpha)=0.05.
    err_h = abs(exc_h - 0.05)
    err_e = abs(exc_e - 0.05) if evt_ok else float("inf")
    winner = "evt" if evt_ok and err_e < err_h else ("historical" if err_h <= err_e else "tie")
    return _res(
        "standard_vs_evt",
        "Standard vs EVT-based tail-risk estimation",
        " Peaks-over-threshold EVT should estimate 95% tail risk more accurately on heavy-tailed data.",
        f"SYNTHETIC Student-t(df=5) returns, n={n}",
        "POT-GPD EVT (eval.risk.evt_pot_cvar)",
        "Historical quantile VaR/CVaR",
        {"var_hist": var_h, "cvar_hist": cvar_h,
         "var_evt": var_evt_val, "cvar_evt": cvar_evt_val,
         "oos_exceed_hist": exc_h, "oos_exceed_evt": exc_e,
         "target_exceed": 0.05,
         "oos_tailmean_hist": tail_h, "oos_tailmean_evt": tail_e,
         "evt_supported": evt_ok,
         "evt_xi": float(var_e.get("xi", float("nan"))),
         "evt_exceedances": int(var_e.get("exceedances", -1))},
        {"n_train": int(train.size), "n_test": int(test.size)},
        ["Single heavy-tailed DGP; EVT advantage is expected by construction here.",
         "evt_pot_cvar requires enough tail exceedances; threshold sensitivity is reported separately in eval.risk.",
         "Backtest is one split, not rolling; Kupiec test available for violation sequences."],
        winner, t0, seed)


# --------------------------------------------------------------- 9. Standard vs DRO portfolio

def exp_standard_vs_dro(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n_assets = 6
    T_hist = _n(scale, 300)
    T_oos = _n(scale, 200)
    rng = np.random.default_rng(seed)
    # Factor structure: market + idiosyncratic, Student-t innovations.
    def gen(T: int) -> np.ndarray:
        mkt = rng.standard_t(6, T) / math.sqrt(1.5)
        idio = rng.standard_t(8, (T, n_assets)) / math.sqrt(2.0)
        load = np.linspace(0.6, 1.4, n_assets)
        return mkt[:, None] * load[None, :] + idio * 0.5
    hist = gen(T_hist)
    oos = gen(T_oos)
    # Standard: min-variance portfolio (shrunk covariance).
    from .risk import shrinkage_covariance
    cov = shrinkage_covariance(hist, shrinkage=0.2)
    w_min = np.linalg.solve(cov + 1e-8 * np.eye(n_assets), np.ones(n_assets))
    w_min /= w_min.sum()
    # DRO/CVaR: Rockafellar-Uryasev on bootstrap scenarios from history.
    scen = hist[rng.integers(0, T_hist, size=T_hist)]
    w_cvar, status = cvar_optimize_weights(scen, np.full(n_assets, 1.0 / n_assets),
                                           alpha=0.95, turnover_lambda=0.0)
    def oos_metrics(w: np.ndarray) -> dict[str, float]:
        r = oos @ w
        m = performance_metrics(r, periods_per_year=252.0)
        return {"sharpe": float(m["sharpe"]), "cvar": float(m["cvar"]),
                "max_drawdown": float(m["max_drawdown"]), "total_return": float(m["total_return"])}
    met_std = oos_metrics(w_min)
    met_dro = oos_metrics(w_cvar)
    winner = "dro" if (met_dro["sharpe"] > met_std["sharpe"] and met_dro["cvar"] <= met_std["cvar"]) else \
             ("standard" if (met_std["sharpe"] >= met_dro["sharpe"] and met_std["cvar"] <= met_dro["cvar"]) else "mixed")
    return _res(
        "standard_vs_dro",
        "Standard vs distributionally robust portfolio",
        "CVaR-optimized weights should reduce tail losses on heavy-tailed OOS data.",
        f"SYNTHETIC factor model, {n_assets} assets, t-innovations",
        "Rockafellar-Uryasev CVaR minimization on bootstrap scenarios (control.cvar_optimize_weights)",
        "Shrinkage min-variance mean-variance portfolio",
        {"oos_standard": met_std, "oos_dro": met_dro,
         "cvar_solver_success": bool(status.get("success")),
         "weights_std_max_abs": float(np.max(np.abs(w_min))),
         "weights_dro_max_abs": float(np.max(np.abs(w_cvar)))},
        {"T_hist": int(T_hist), "T_oos": int(T_oos), "n_assets": int(n_assets)},
        ["Min-variance ignores expected returns; comparison is risk-focused, not return-seeking.",
         "Scenarios are bootstrap resamples of the same history (no regime shift tested).",
         "Single OOS window; no walk-forward repetition."],
        winner, t0, seed)


# --------------------------------------------------------------- 10. Fixed vs adaptive market making

def exp_fixed_vs_adaptive_mm(seed: int = 0, scale: str = "test") -> BenchmarkResult:
    t0 = time.perf_counter()
    n_steps = _n(scale, 1500)
    rng = np.random.default_rng(seed)
    S0, sigma_d, dt = 100.0, 0.2, 0.01
    gamma, kappa = 0.5, 5.0

    def run(adaptive: bool) -> dict[str, float]:
        mid = S0
        cash = 0.0
        inv = 0.0
        pnl_steps = np.empty(n_steps)
        inv_path = np.empty(n_steps)
        rets_hist = []
        half_spread = 0.2  # fixed strategy constant spread (~per-step vol scale)
        for t in range(n_steps):
            if adaptive:
                # Annualize the trailing per-step vol estimate for AS units.
                sig_hat = (float(np.std(rets_hist[-100:])) / math.sqrt(dt)
                           if len(rets_hist) >= 20 else sigma_d / math.sqrt(dt))
                tau = max(0.05, (n_steps - t) / n_steps)
                res, hs, _ = avellaneda_stoikov_quotes(mid, inv, tau, gamma, max(sig_hat, 1e-4), kappa)
            else:
                res, hs = mid, half_spread
            bid, ask = res - hs, res + hs
            z = rng.standard_normal()
            mid_new = mid * math.exp((0.0 - 0.5 * sigma_d * sigma_d) * dt + sigma_d * math.sqrt(dt) * z)
            # Conservative fill rule: resting order fills only if mid trades through it.
            if mid_new < bid:
                cash -= bid; inv += 1.0
            elif mid_new > ask:
                cash += ask; inv -= 1.0
            pnl = cash + inv * mid_new
            pnl_steps[t] = pnl
            inv_path[t] = inv
            rets_hist.append(math.log(mid_new / mid))
            mid = mid_new
        final = cash + inv * mid
        m = performance_metrics(np.diff(pnl_steps) / S0, periods_per_year=252.0)
        return {"final_pnl": float(final - S0 * 0), "pnl_per_step": float(np.mean(np.diff(pnl_steps))),
                "sharpe": float(m["sharpe"]), "max_abs_inventory": float(np.max(np.abs(inv_path))),
                "inventory_rmse": float(np.sqrt(np.mean(inv_path ** 2))),
                "n_fills_proxy": float(np.mean(np.abs(np.diff(inv_path)) > 0))}

    fixed = run(False)
    adap = run(True)
    # Economic criterion: PnL per step, with inventory control as tiebreak.
    # AS theory predicts adaptive quoting trades slightly less edge for much
    # lower inventory variance; a dominant win requires both.
    if adap["pnl_per_step"] > fixed["pnl_per_step"] and adap["inventory_rmse"] <= fixed["inventory_rmse"]:
        winner = "adaptive"
    elif fixed["pnl_per_step"] > adap["pnl_per_step"] and fixed["inventory_rmse"] <= adap["inventory_rmse"]:
        winner = "fixed"
    else:
        winner = "mixed"
    return _res(
        "fixed_vs_adaptive_mm",
        "Fixed vs adaptive market making",
        "Inventory-and-volatility-aware Avellaneda-Stoikov quoting should improve risk-adjusted PnL.",
        f"SYNTHETIC GBM mid, {n_steps} steps, conservative trade-through fill model",
        "Adaptive AS quotes (inventory reservation + trailing-vol spread)",
        "Fixed half-spread, mid-pegged reservation",
        {"fixed": fixed, "adaptive": adap},
        {"n_steps": int(n_steps)},
        ["Fill model is a simplified trade-through proxy, NOT an exchange matching engine.",
         "No queue position, adverse selection beyond trade-through, or rebates.",
         "Single GBM path regime; no volatility clustering in the mid itself."],
        winner, t0, seed)


# --------------------------------------------------------------- runner

_EXPERIMENTS = {
    "hawkes_vs_poisson": exp_hawkes_vs_poisson,
    "marked_vs_unmarked": exp_marked_vs_unmarked,
    "heston_vs_sabr": exp_heston_vs_sabr,
    "heston_vs_rough_vol": exp_heston_vs_rough_vol,
    "static_vs_dynamic_coint": exp_static_vs_dynamic_coint,
    "ou_vs_regime_ou": exp_ou_vs_regime_ou,
    "twap_vs_optimized_exec": exp_twap_vs_optimized_exec,
    "standard_vs_evt": exp_standard_vs_evt,
    "standard_vs_dro": exp_standard_vs_dro,
    "fixed_vs_adaptive_mm": exp_fixed_vs_adaptive_mm,
}


def list_experiments() -> list[str]:
    return sorted(_EXPERIMENTS)


def run_benchmark(experiment_id: str, *, seed: int = 0, scale: str = "test") -> BenchmarkResult:
    if experiment_id not in _EXPERIMENTS:
        raise ValueError(f"unknown experiment '{experiment_id}'; available: {list_experiments()}")
    return _EXPERIMENTS[experiment_id](seed=seed, scale=scale)


def run_all_benchmarks(*, seed: int = 0, scale: str = "test") -> list[BenchmarkResult]:
    return [run_benchmark(eid, seed=seed, scale=scale) for eid in list_experiments()]


def benchmark_report(results: list[BenchmarkResult]) -> dict[str, object]:
    """Aggregate report: per-experiment winner, status counts, honest summary."""
    wins: dict[str, int] = {}
    for r in results:
        wins[r.winner] = wins.get(r.winner, 0) + 1
    return {
        "n_experiments": len(results),
        "completed": sum(1 for r in results if r.status == "COMPLETED"),
        "winner_counts": wins,
        "experiments": [r.to_dict() for r in results],
        "data_kind": "SYNTHETIC",
        "note": "All results are synthetic-data methodological benchmarks; "
                "no real-market performance claims are made.",
    }
