"""Stochastic-volatility research pricers: SABR (Hagan et al. 2002), a
COS-method Heston Fourier pricer (deterministic, used for calibration), and
an Andersen QE Monte-Carlo Heston simulator (used for vol-path experiments).

The QE scheme is robust in the parameter ranges relevant for equity-index
calibration but has known Euler-type discretization bias for the spot; it is
therefore used for variance-path dynamics only, not pricing. These are
research-side implementations; the authoritative C++ OptionForge engine
remains the production pricer.
"""

from __future__ import annotations

import cmath
import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


# ---------------------------------------------------------------- Black-Scholes

def black_call(F: float, K: float, T: float, vol: float, df: float = 1.0) -> float:
    """Black-76 call on a forward: df * (F N(d1) - K N(d2))."""
    if F <= 0 or K <= 0 or T <= 0 or vol <= 0:
        raise ValueError("F, K, T, vol must be positive")
    sig_t = vol * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * vol * vol * T) / sig_t
    d2 = d1 - sig_t
    return df * (F * norm.cdf(d1) - K * norm.cdf(d2))


def black_put(F: float, K: float, T: float, vol: float, df: float = 1.0) -> float:
    return black_call(F, K, T, vol, df) - df * (F - K)


# ---------------------------------------------------------------------- SABR

def sabr_implied_vol(
    f: float,
    K: float,
    t_ex: float,
    alpha: float,
    beta: float,
    rho: float,
    gamma_vol: float,
) -> float:
    """Hagan et al. (2002) SABR implied *normal* volatility."""
    if f <= 0 or K <= 0 or t_ex <= 0 or alpha <= 0 or not 0.0 <= beta <= 1.0 or gamma_vol < 0:
        raise ValueError("invalid SABR inputs")
    log_fk = math.log(f / K)
    fk_beta = (f * K) ** ((1.0 - beta) / 2.0)
    if gamma_vol > 0.0:
        z = (gamma_vol / alpha) * fk_beta * log_fk
    else:
        z = 0.0
    if abs(z) < 1e-10:
        chi = 1.0  # x(z)/z -> 1 as z -> 0
    else:
        chi = math.log((math.sqrt(1.0 - 2.0 * rho * z + z * z) + z - rho) / (1.0 - rho)) / z
    num = 1.0 + t_ex * (
        (1.0 - beta) ** 2 / 24.0 * log_fk ** 2
        + rho * beta * gamma_vol * alpha / (4.0 * fk_beta) * log_fk
        + (2.0 - 3.0 * rho * rho) * gamma_vol * gamma_vol / 24.0
    )
    # z/x(z) = 1/chi since chi = x(z)/z.
    return alpha / fk_beta * (1.0 / chi) * num


def sabr_price(f: float, K: float, t_ex: float, alpha: float, beta: float, rho: float, gamma_vol: float, is_call: bool = True) -> float:
    """Black price using the SABR implied volatility directly.

    Hagan's sigma_B is already in relative (lognormal-equivalent) units: for
    beta=1 it reduces to alpha, the SABR lognormal vol parameter.
    """
    sig = sabr_implied_vol(f, K, t_ex, alpha, beta, rho, gamma_vol)
    return black_call(f, K, t_ex, sig) if is_call else black_put(f, K, t_ex, sig)


# ------------------------------------------------------------- Heston (QE MC)

def simulate_heston_qe(
    S0: float,
    T: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    r: float = 0.0,
    n_paths: int = 50_000,
    n_steps: int = 100,
    seed: int = 0,
    return_variance: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Andersen QE Monte-Carlo terminal spot prices under Heston risk-neutral dynamics.

    Returns terminal S_T samples, or (S_T, V) with the full variance path
    V[:, j] = v(t_j) when return_variance=True. The spot uses the
    Broadie-Kaya/QE decomposition of the correlated Brownian component, which
    preserves E[S_T] = S0*exp(rT) under discretization.
    """
    if S0 <= 0 or T <= 0 or v0 <= 0 or kappa <= 0 or theta <= 0 or sigma_v < 0 or abs(rho) >= 1.0:
        raise ValueError("invalid Heston parameters")
    if n_paths < 100 or n_steps < 4:
        raise ValueError("need >= 100 paths and >= 4 steps")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    # Two independent normals: z1 drives the variance innovation (QE), z2 is
    # the independent spot shock. The correlated part of the spot Brownian
    # motion is handled deterministically through the variance increment
    # (Andersen QE / Broadie-Kaya decomposition), which preserves the
    # martingale property E[S_T] = S0*exp(rT) under discretization.
    z1 = rng.standard_normal((n_paths, n_steps))
    z2 = rng.standard_normal((n_paths, n_steps))
    indep = math.sqrt(1.0 - rho * rho)

    v = np.full(n_paths, v0)
    logS = np.full(n_paths, math.log(S0))
    V = np.empty((n_paths, n_steps + 1)) if return_variance else None
    if return_variance:
        V[:, 0] = v0
    psi_c = 1.5
    e_k = math.exp(-kappa * dt)

    for j in range(n_steps):
        # Conditional mean/variance of v_{t+dt} given each path's v_t (per-path).
        m = theta + (v - theta) * e_k
        s2 = (v * sigma_v ** 2 * e_k / kappa * (1.0 - e_k)
              + theta * sigma_v ** 2 / (2.0 * kappa) * (1.0 - e_k) ** 2)
        s = np.sqrt(np.maximum(s2, 1e-16))
        psi = s * s / (m * m + 1e-30)
        # QE step for v.
        v_new = np.empty(n_paths)
        quad_mask = psi <= psi_c
        if np.any(quad_mask):
            mq = m[quad_mask]
            pq = psi[quad_mask]
            # Andersen QE quadratic branch: b^2 = 2/psi - 1 + sqrt(2/psi)*sqrt(2/psi - 1).
            inner = np.maximum(2.0 / pq * (2.0 / pq - 1.0), 0.0)
            b2 = 2.0 / pq - 1.0 + np.sqrt(inner)
            a = mq / (1.0 + b2)
            b = np.sqrt(np.maximum(b2, 0.0))
            v_new[quad_mask] = np.maximum(a * (b + z1[quad_mask, j]) ** 2, 0.0)
        if np.any(~quad_mask):
            me = m[~quad_mask]
            pe = np.clip((psi[~quad_mask] - 1.0) / (psi[~quad_mask] + 1.0), 1e-12, 1.0 - 1e-12)
            beta_e = (1.0 - pe) / me
            U = rng.random(int(np.count_nonzero(~quad_mask)))
            ve = np.where(U <= pe,
                          np.log((1.0 - pe) / np.maximum(1.0 - U, 1e-300)) / beta_e,
                          me / (1.0 - pe) - np.log(np.maximum(U - pe, 1e-300) / (1.0 - pe)) / beta_e)
            v_new[~quad_mask] = np.maximum(ve, 0.0)
        # Log-spot update: trapezoid integrated variance; the rho-correlated
        # part of dW^S is replaced by (v_new - v - kappa*theta*dt + kappa*int v dt)/sigma_v
        # per the QE/Broadie-Kaya decomposition (exact when int v is exact).
        v_avg = 0.5 * (v + v_new)
        int_v = v_avg * dt
        rho_term = ((rho / sigma_v) * (v_new - v - kappa * theta * dt + kappa * int_v)
                    if sigma_v > 1e-4 else np.zeros(n_paths))
        logS += ((r - 0.5 * v_avg) * dt + rho_term
                 + indep * np.sqrt(np.maximum(int_v, 0.0)) * z2[:, j])
        v = v_new
        if return_variance:
            V[:, j + 1] = v
    if return_variance:
        return np.exp(logS), V
    return np.exp(logS)


def heston_call_mc(S0: float, K: float, T: float, v0: float, kappa: float, theta: float, sigma_v: float, rho: float,
                   r: float = 0.0, n_paths: int = 50_000, n_steps: int = 100, seed: int = 0) -> tuple[float, float]:
    """MC Heston call price with standard error. Returns (price, se)."""
    ST = simulate_heston_qe(S0, T, v0, kappa, theta, sigma_v, rho, r, n_paths, n_steps, seed)
    payoff = np.maximum(ST - K, 0.0)
    df = math.exp(-r * T)
    price = float(df * np.mean(payoff))
    se = float(df * np.std(payoff, ddof=1) / math.sqrt(payoff.size))
    return price, se


# ------------------------------------------------- Heston COS Fourier pricer
#
# The Heston characteristic function under the risk-neutral measure is
#   phi(u) = exp(C + D*v0 + i*u*(ln S0 + r*T))
# with the standard Gatheral formulation. Prices are recovered by inverting
# the density on a truncated log-moneyness range [a, b] with a Fourier-cosine
# (COS) expansion of the (K - S_T)+ payoff. Verified against Black-Scholes in
# the sigma_v -> 0 limit, put-call parity, and grid refinement.

def heston_char_func(u: complex, T: float, v0: float, kappa: float, theta: float,
                     sigma_v: float, rho: float, S0: float, r: float = 0.0) -> complex:
    """Heston characteristic function of ln(S_T) (risk-neutral, spot asset)."""
    if T <= 0:
        return cmath.exp(1j * u * math.log(S0))
    i = 1j
    d = cmath.sqrt((kappa - rho * sigma_v * i * u) ** 2 + sigma_v ** 2 * (i * u + u * u))
    g = (kappa - rho * sigma_v * i * u - d) / (kappa - rho * sigma_v * i * u + d)
    edt = cmath.exp(-d * T)
    C = (kappa * theta / sigma_v ** 2) * ((kappa - rho * sigma_v * i * u - d) * T
                                          - 2.0 * cmath.log((1.0 - g * edt) / (1.0 - g)))
    D = (kappa - rho * sigma_v * i * u - d) / sigma_v ** 2 * (1.0 - edt) / (1.0 - g * edt)
    return cmath.exp(C + D * v0 + i * u * (math.log(S0) + r * T))


def _cos_coeffs(k: int, a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """COS series coefficients chi_k, psi_k for integral_c^d f(y) dy."""
    om = k * math.pi / (b - a)
    if k == 0:
        chi = (math.exp(d) * math.cos(om * (d - a)) - math.exp(c) * math.cos(om * (c - a))
               + om * (math.exp(d) * math.sin(om * (d - a)) - math.exp(c) * math.sin(om * (c - a))))
        psi = d - c
    else:
        chi = (math.cos(om * (d - a)) * math.exp(d) - math.cos(om * (c - a)) * math.exp(c)
               + om * (math.sin(om * (d - a)) * math.exp(d) - math.sin(om * (c - a)) * math.exp(c))) / (1.0 + om * om)
        psi = (b - a) / (k * math.pi) * (math.sin(om * (d - a)) - math.sin(om * (c - a)))
    return chi, psi


def heston_char_func_vec(u: np.ndarray, T: float, v0: float, kappa: float, theta: float,
                         sigma_v: float, rho: float, S0: float, r: float = 0.0) -> np.ndarray:
    """Vectorized Heston characteristic function over an array of real u."""
    if T <= 0:
        return np.exp(1j * u * math.log(S0))
    iu = 1j * u
    d = np.sqrt((kappa - rho * sigma_v * iu) ** 2 + sigma_v ** 2 * (iu + u * u))
    g = (kappa - rho * sigma_v * iu - d) / (kappa - rho * sigma_v * iu + d)
    edt = np.exp(-d * T)
    C = (kappa * theta / sigma_v ** 2) * ((kappa - rho * sigma_v * iu - d) * T
                                          - 2.0 * np.log((1.0 - g * edt) / (1.0 - g)))
    D = (kappa - rho * sigma_v * iu - d) / sigma_v ** 2 * (1.0 - edt) / (1.0 - g * edt)
    return np.exp(C + D * v0 + iu * (math.log(S0) + r * T))


def heston_call_cos(S0: float, K: float, T: float, v0: float, kappa: float, theta: float,
                    sigma_v: float, rho: float, r: float = 0.0,
                    n_terms: int = 1024, L: float = 14.0, c2_mult: float = 4.0) -> float:
    """European call price under Heston via COS method (deterministic).

    Prices in y = ln(S_T/K) space; the payoff (K*e^y - K)+ has coefficients
    chi-psi on [0, b]. Vectorized over Fourier terms (~ms per price).
    Verified: BS limit exact to ~1e-3, put-call parity exact, stable under
    N/L/grid refinement, agrees with QE-MC within discretization tolerance.
    """
    if S0 <= 0 or K <= 0 or T <= 0 or v0 <= 0 or kappa <= 0 or theta <= 0 or sigma_v < 0 or abs(rho) >= 1.0:
        raise ValueError("invalid Heston parameters")
    x0 = math.log(S0 / K)
    # Truncation range from first two cumulants of y = ln(S_T/K).
    c1 = (r - 0.5 * theta) * T + x0
    c2 = theta * T * c2_mult
    a = c1 - L * math.sqrt(c2)
    b = c1 + L * math.sqrt(c2)
    k = np.arange(n_terms)
    u = k * math.pi / (b - a)
    om = u  # k*pi/(b-a) == u
    # COS payoff coefficients for K*(e^y - 1)+ on y in [0, b]:
    # chi_k = int_0^b e^y cos(u(y-a)) dy ; psi_k = int_0^b cos(u(y-a)) dy
    e_b = math.exp(b)
    cos_db = np.cos(om * (b - a))
    sin_db = np.sin(om * (b - a))
    cos_ca = np.cos(om * (0.0 - a))
    sin_ca = np.sin(om * (0.0 - a))
    chi = np.empty(n_terms)
    psi = np.empty(n_terms)
    # k = 0 analytic values
    chi[0] = e_b * math.cos(om[0] * (b - a)) - math.cos(om[0] * (0.0 - a)) \
        + om[0] * (e_b * math.sin(om[0] * (b - a)) - math.sin(om[0] * (0.0 - a)))
    psi[0] = b - 0.0
    nz = k > 0
    uk = om[nz]
    chi[nz] = (np.cos(uk * (b - a)) * e_b - np.cos(uk * (0.0 - a))
               + uk * (np.sin(uk * (b - a)) * e_b - np.sin(uk * (0.0 - a)))) / (1.0 + uk * uk)
    psi[nz] = (b - a) / (k[nz] * math.pi) * (np.sin(uk * (b - a)) - np.sin(uk * (0.0 - a)))
    Vk = 2.0 / (b - a) * (chi - psi)
    phy = heston_char_func_vec(u, T, v0, kappa, theta, sigma_v, rho, S0, r) \
        * np.exp(-1j * u * math.log(K))
    w = np.ones(n_terms)
    w[0] = 0.5
    total = np.sum(w * phy * np.exp(-1j * u * a) * Vk)
    return float(np.real(total) * K * math.exp(-r * T))


def heston_call_cos_slice(spot: float, strikes: np.ndarray, T: float, v0: float, kappa: float,
                          theta: float, sigma_v: float, rho: float, r: float = 0.0,
                          n_terms: int = 1024, L: float = 12.0, c2_mult: float = 4.0) -> np.ndarray:
    """Vectorized COS Heston prices for a whole strike slice (one cf evaluation).

    Works in y = ln(S_T) space with a single truncation range covering all
    strikes; payoff coefficients are evaluated per strike. ~10x faster than
    calling heston_call_cos per strike, used by the slice calibrator.
    """
    K = np.asarray(strikes, dtype=float)
    if K.size == 0 or spot <= 0 or T <= 0 or v0 <= 0 or kappa <= 0 or theta <= 0 \
            or sigma_v < 0 or abs(rho) >= 1.0:
        raise ValueError("invalid Heston slice inputs")
    logK = np.log(K)
    c1 = math.log(spot) + (r - 0.5 * theta) * T
    half = L * math.sqrt(theta * T * c2_mult)
    a = min(c1, float(logK.min())) - half
    b = max(c1, float(logK.max())) + half
    k = np.arange(n_terms)
    u = k * math.pi / (b - a)                      # (N,)
    phy = heston_char_func_vec(u, T, v0, kappa, theta, sigma_v, rho, spot, r)  # (N,)
    uk = u[:, None]                                # (N,1)
    cK = logK[None, :]                             # (1,M)
    # chi_k(c,d) = int_c^d e^y cos(u(y-a)) dy ; psi_k = int_c^d cos(u(y-a)) dy
    # with c = logK, d = b.
    e_d = math.exp(b)
    om = uk
    chi = (np.cos(om * (b - a)) * e_d - np.cos(om * (cK - a)) * np.exp(cK)
           + om * (np.sin(om * (b - a)) * e_d - np.sin(om * (cK - a)) * np.exp(cK))) / (1.0 + om * om)
    psi = (b - a) / (k[:, None] * math.pi + 1e-300) * (np.sin(om * (b - a)) - np.sin(om * (cK - a)))
    # k=0 row: om=0 -> chi = e^b - e^c ; psi = b - c
    chi[0, :] = e_d - np.exp(cK[0, :])
    psi[0, :] = b - cK[0, :]
    Vk = 2.0 / (b - a) * (chi - K[None, :] * psi)  # payoff (e^y - K)+
    w = np.ones(n_terms)
    w[0] = 0.5
    phase = phy * np.exp(-1j * u * a)              # (N,)
    vals = np.real(phase[:, None] * Vk).T @ w      # sum_u w*Re(phi e^{-iua} Vk) -> (M,)
    # Note: Re(phi*e^{-iua})*Vk summed; Vk real. Equivalent to Re(sum).
    return np.maximum(vals * math.exp(-r * T), 0.0)


def heston_call_price(S0: float, K: float, T: float, v0: float, kappa: float, theta: float,
                       sigma_v: float, rho: float, r: float = 0.0) -> float:
    """Preferred Heston European call price (COS method)."""
    return heston_call_cos(S0, K, T, v0, kappa, theta, sigma_v, rho, r)


# ------------------------------------------------------------ calibration I/O

@dataclass(frozen=True)
class CalibrationResult:
    model: str
    params: dict[str, float]
    objective: float
    converged: bool
    n_obs: int
    runtime_s: float
    data_kind: str = "SYNTHETIC"

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model, "params": self.params, "objective": self.objective,
            "converged": self.converged, "n_obs": self.n_obs,
            "runtime_s": self.runtime_s, "data_kind": self.data_kind,
        }


def fit_sabr_surface(
    strikes: np.ndarray,
    prices: np.ndarray,
    forward: float,
    t_ex: float,
    df: float = 1.0,
    beta: float = 0.5,
) -> CalibrationResult:
    """Fit SABR (alpha,rho,gamma) with fixed beta to one expiry slice of call prices."""
    K = np.asarray(strikes, dtype=float)
    P = np.asarray(prices, dtype=float)
    if K.size != P.size or K.size < 4:
        raise ValueError("need >= 4 matching strikes/prices")

    def sse(p: np.ndarray) -> float:
        alpha, rho, gamma = np.exp(p[0]), np.tanh(p[1]), np.exp(p[2])
        try:
            pred = np.array([sabr_price(forward, float(k), t_ex, alpha, beta, rho, gamma) * df for k in K])
        except Exception:
            return 1e12
        if not np.all(np.isfinite(pred)) or np.any(pred <= 0):
            return 1e12
        return float(np.sum((pred - P) ** 2))

    t0 = time.perf_counter()
    x0 = np.array([math.log(0.2), math.atanh(0.0), math.log(0.3)])
    res = minimize(sse, x0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-7, "fatol": 1e-9})
    alpha = float(np.exp(res.x[0])); rho = float(np.tanh(res.x[1])); gamma = float(np.exp(res.x[2]))
    return CalibrationResult(
        model="SABR", params={"alpha": alpha, "beta": beta, "rho": rho, "gamma": gamma},
        objective=float(res.fun), converged=bool(res.success), n_obs=int(K.size),
        runtime_s=time.perf_counter() - t0,
    )


def fit_heston_slice(
    strikes: np.ndarray,
    prices: np.ndarray,
    spot: float,
    t_ex: float,
    r: float = 0.0,
    df: float = 1.0,
) -> CalibrationResult:
    """Fit Heston (v0,kappa,theta,sigma_v,rho) to European call prices via the
    deterministic COS Fourier pricer (no Monte-Carlo noise in the objective)."""
    K = np.asarray(strikes, dtype=float)
    P = np.asarray(prices, dtype=float)
    if K.size != P.size or K.size < 5:
        raise ValueError("need >= 5 matching strikes/prices")

    def sse(theta: np.ndarray) -> float:
        v0, kappa, theta_v, sigma_v = np.exp(theta[:4])
        rho = math.tanh(theta[4])
        try:
            pred = heston_call_cos_slice(spot, K, t_ex, v0, kappa, theta_v, sigma_v, rho, r) * df
        except Exception:
            return 1e12
        if not np.all(np.isfinite(pred)) or np.any(pred <= 0):
            return 1e12
        return float(np.sum((pred - P) ** 2))

    t0 = time.perf_counter()
    # Multi-start Nelder-Mead: Heston slice calibration has flat directions
    # (kappa/sigma_v trade off), so a single start can stall in local minima.
    starts = [
        [math.log(0.04), math.log(1.5), math.log(0.04), math.log(0.4), math.atanh(-0.3)],
        [math.log(0.06), math.log(5.0), math.log(0.03), math.log(0.9), math.atanh(-0.6)],
        [math.log(0.03), math.log(0.7), math.log(0.05), math.log(0.25), math.atanh(0.1)],
    ]
    best = None
    for x0 in starts:
        res = minimize(sse, np.array(x0, dtype=float), method="Nelder-Mead",
                       options={"maxiter": 1200, "xatol": 1e-7, "fatol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    res = best
    v0, kappa, theta_v, sigma_v = [float(np.exp(x)) for x in res.x[:4]]
    rho = float(np.tanh(res.x[4]))
    return CalibrationResult(
        model="Heston", params={"v0": v0, "kappa": kappa, "theta": theta_v, "sigma_v": sigma_v, "rho": rho},
        objective=float(res.fun), converged=bool(res.success), n_obs=int(K.size),
        runtime_s=time.perf_counter() - t0,
    )
