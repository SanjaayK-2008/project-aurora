#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../contracts/contracts.hpp"

namespace aurora::optionforge {

constexpr double kPi = 3.14159265358979323846;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;

// Minimal forward-mode dual number for exact AD Greek cross-checks.
struct Dual {
    double val{0.0};
    double dot{0.0};
    constexpr Dual(double v = 0.0, double d = 0.0) : val(v), dot(d) {}
};
inline Dual operator+(Dual a, Dual b) { return {a.val + b.val, a.dot + b.dot}; }
inline Dual operator-(Dual a, Dual b) { return {a.val - b.val, a.dot - b.dot}; }
inline Dual operator-(Dual a) { return {-a.val, -a.dot}; }
inline Dual operator*(Dual a, Dual b) { return {a.val * b.val, a.val * b.dot + a.dot * b.val}; }
inline Dual operator/(Dual a, Dual b) {
    return {a.val / b.val, (a.dot * b.val - a.val * b.dot) / (b.val * b.val)};
}
inline Dual exp(Dual a) {
    const double e = std::exp(a.val);
    return {e, e * a.dot};
}
inline Dual log(Dual a) { return {std::log(a.val), a.dot / a.val}; }
inline Dual sqrt(Dual a) {
    const double s = std::sqrt(a.val);
    return {s, 0.5 * a.dot / s};
}
inline double norm_cdf(double x) { return 0.5 * std::erfc(-x * kInvSqrt2); }
inline double norm_pdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }
inline Dual norm_cdf(Dual x) { return {norm_cdf(x.val), norm_pdf(x.val) * x.dot}; }

// Black-Scholes / Black-76 analytic pricing under risk-neutral measure Q.
// ASSUMPTIONS (Q): frictionless market, constant r, q, sigma; lognormal spot/forward; European exercise.
// INCOMPLETENESS: real stochastic vol, jumps, discrete hedging & liquidity costs break perfect replication.
struct BSResult {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0};  // per year
    double rho{0.0};
};

inline void validate_bs_inputs(double spot_or_fwd, double K, double T, double sigma, OptionType opt) {
    if (opt != OptionType::CALL && opt != OptionType::PUT) {
        throw std::invalid_argument("OptionType must be CALL or PUT");
    }
    if (!std::isfinite(spot_or_fwd) || spot_or_fwd <= 0.0 || !std::isfinite(K) || K <= 0.0) {
        throw std::invalid_argument("Underlying and strike must be finite and > 0");
    }
    if (!std::isfinite(T) || T < 0.0) {
        throw std::invalid_argument("Time to expiry T must be >= 0");
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        throw std::invalid_argument("Volatility sigma must be >= 0");
    }
}

inline BSResult black_scholes(double S, double K, double T, double r, double q, double sigma, OptionType opt) {
    validate_bs_inputs(S, K, T, sigma, opt);
    const double sgn = (opt == OptionType::CALL) ? 1.0 : -1.0;
    const double df_r = std::exp(-r * T);
    const double df_q = std::exp(-q * T);
    if (T == 0.0 || sigma == 0.0) {
        const double fwd_val = sgn * (S * df_q - K * df_r);
        BSResult out;
        out.price = std::max(0.0, fwd_val);
        out.delta = (fwd_val > 0.0) ? sgn * df_q : 0.0;
        return out;
    }
    const double sqrtT = std::sqrt(T);
    const double sigSqrtT = sigma * sqrtT;
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigSqrtT;
    const double d2 = d1 - sigSqrtT;
    const double nd1 = norm_cdf(sgn * d1);
    const double nd2 = norm_cdf(sgn * d2);
    const double pdf1 = norm_pdf(d1);

    BSResult out;
    out.price = sgn * (S * df_q * nd1 - K * df_r * nd2);
    out.delta = sgn * df_q * nd1;
    out.gamma = df_q * pdf1 / (S * sigSqrtT);
    out.vega = S * df_q * pdf1 * sqrtT;
    out.theta = -(S * df_q * pdf1 * sigma) / (2.0 * sqrtT)
                - sgn * r * K * df_r * nd2
                + sgn * q * S * df_q * nd1;
    out.rho = sgn * K * T * df_r * nd2;
    return out;
}

inline Dual black_scholes_dual(Dual S, Dual K, Dual T, Dual r, Dual q, Dual sigma, OptionType opt) {
    const double sgn = (opt == OptionType::CALL) ? 1.0 : -1.0;
    const Dual sqrtT = sqrt(T);
    const Dual sigSqrtT = sigma * sqrtT;
    const Dual d1 = (log(S / K) + (r - q + Dual(0.5) * sigma * sigma) * T) / sigSqrtT;
    const Dual d2 = d1 - sigSqrtT;
    return Dual(sgn) * (S * exp(-q * T) * norm_cdf(Dual(sgn) * d1) - K * exp(-r * T) * norm_cdf(Dual(sgn) * d2));
}

inline BSResult black76(double F, double K, double T, double r, double sigma, OptionType opt) {
    // Treat F as the underlying variable with carry q=r. Greeks are with
    // respect to the forward, and rho holds the forward fixed.
    BSResult out = black_scholes(F, K, T, r, r, sigma, opt);
    out.rho = -T * out.price;
    out.theta = r * out.price;
    if (T > 0.0 && sigma > 0.0) {
        const double d1 = (std::log(F / K) + 0.5 * sigma * sigma * T) / (sigma * std::sqrt(T));
        out.theta -= std::exp(-r * T) * F * norm_pdf(d1) * sigma / (2.0 * std::sqrt(T));
    }
    return out;
}

// Bracketed implied volatility inversion (safeguarded Newton-Raphson + bisection).
// Rejects arbitrage-violating prices with std::domain_error.
inline double implied_vol_bs(
    double target_price, double S, double K, double T, double r, double q, OptionType opt,
    double vol_lo = 1e-6, double vol_hi = 5.0, int max_iter = 100, double tol = 1e-10) {
    validate_bs_inputs(S, K, T, 0.2, opt);
    if (T <= 0.0) throw std::domain_error("Cannot invert IV at T <= 0");

    const double df_r = std::exp(-r * T);
    const double df_q = std::exp(-q * T);
    const double lower = (opt == OptionType::CALL) ? std::max(0.0, S * df_q - K * df_r)
                                                   : std::max(0.0, K * df_r - S * df_q);
    const double upper = (opt == OptionType::CALL) ? S * df_q : K * df_r;
    if (target_price < lower - 1e-10 || target_price > upper + 1e-10) {
        throw std::domain_error("Option price violates no-arbitrage bounds");
    }
    if (std::fabs(target_price - lower) < 1e-12) return vol_lo;

    double lo = vol_lo, hi = vol_hi;
    double flo = black_scholes(S, K, T, r, q, lo, opt).price - target_price;
    double fhi = black_scholes(S, K, T, r, q, hi, opt).price - target_price;
    if (flo * fhi > 0.0) throw std::domain_error("IV root not bracketed in [vol_lo, vol_hi]");

    double sigma = 0.5 * (lo + hi);
    for (int i = 0; i < max_iter; ++i) {
        const BSResult res = black_scholes(S, K, T, r, q, sigma, opt);
        const double f = res.price - target_price;
        if (std::fabs(f) < tol) return sigma;
        if (f < 0.0) lo = sigma;
        else hi = sigma;
        if (res.vega > 1e-10) {
            const double cand = sigma - f / res.vega;
            sigma = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
        } else {
            sigma = 0.5 * (lo + hi);
        }
    }
    return sigma;
}

// Heston (1993) stochastic volatility parameters (Q measure).
struct HestonParams {
    double v0{0.04};     // initial variance
    double kappa{2.0};   // mean reversion speed
    double theta{0.04};  // long-run variance
    double xi{0.3};      // vol of vol
    double rho{-0.7};    // spot-vol correlation
};

inline std::complex<double> heston_char_func(
    double u, double S, double T, double r, double q, const HestonParams& hp, bool use_p1) {
    // Albrecher et al. (2007) "little Heston trap" formulation (numerically stable across maturities).
    const std::complex<double> i(0.0, 1.0);
    const double phi_j = use_p1 ? 0.5 : -0.5;
    const double b = use_p1 ? (hp.kappa - hp.rho * hp.xi) : hp.kappa;
    const std::complex<double> iu(0.0, u);
    const double xi2 = hp.xi * hp.xi;
    const std::complex<double> a = hp.kappa * hp.theta;
    const std::complex<double> d = std::sqrt(
        std::pow(hp.rho * hp.xi * iu - b, 2.0) - xi2 * (2.0 * phi_j * iu - u * u));
    const std::complex<double> g = (b - hp.rho * hp.xi * iu - d) / (b - hp.rho * hp.xi * iu + d);
    const std::complex<double> e_dT = std::exp(-d * T);
    const std::complex<double> C =
        (r - q) * iu * T + (a / xi2) * ((b - hp.rho * hp.xi * iu - d) * T - 2.0 * std::log((1.0 - g * e_dT) / (1.0 - g)));
    const std::complex<double> D = ((b - hp.rho * hp.xi * iu - d) / xi2) * ((1.0 - e_dT) / (1.0 - g * e_dT));
    return std::exp(C + D * hp.v0 + iu * std::log(S));
}

inline double heston_price(
    double S, double K, double T, double r, double q, const HestonParams& hp, OptionType opt,
    double u_max = 120.0, int n_steps = 800) {
    validate_bs_inputs(S, K, T, std::sqrt(std::max(0.0, hp.v0)), opt);
    if (T == 0.0) return black_scholes(S, K, 0.0, r, q, 0.0, opt).price;
    if (n_steps % 2 != 0) ++n_steps;

    const double du = u_max / static_cast<double>(n_steps);
    const double logK = std::log(K);
    const std::complex<double> i(0.0, 1.0);
    double int1 = 0.0, int2 = 0.0;

    // Composite midpoint rule avoids the removable singularity at u = 0.
    for (int k = 0; k < n_steps; ++k) {
        const double u = (static_cast<double>(k) + 0.5) * du;
        const std::complex<double> ek = std::exp(-i * u * logK);
        const std::complex<double> f1 = heston_char_func(u, S, T, r, q, hp, true);
        const std::complex<double> f2 = heston_char_func(u, S, T, r, q, hp, false);
        int1 += std::real(ek * f1 / (i * u));
        int2 += std::real(ek * f2 / (i * u));
    }
    const double P1 = 0.5 + du * int1 / kPi;
    const double P2 = 0.5 + du * int2 / kPi;
    const double call = S * std::exp(-q * T) * P1 - K * std::exp(-r * T) * P2;
    if (opt == OptionType::CALL) return call;
    return call - S * std::exp(-q * T) + K * std::exp(-r * T);  // exact put-call parity
}

// Raw SVI slice: w(k) = a + b * (rho*(k - m) + sqrt((k - m)^2 + sigma^2)).
struct SVIParams {
    double a{0.02};
    double b{0.10};
    double rho{-0.5};
    double m{0.0};
    double sigma{0.10};

    double w(double k) const {
        const double dk = k - m;
        return a + b * (rho * dk + std::sqrt(dk * dk + sigma * sigma));
    }
    double dw_dk(double k) const {
        const double dk = k - m;
        return b * (rho + dk / std::sqrt(dk * dk + sigma * sigma));
    }
    double d2w_dk2(double k) const {
        const double dk = k - m;
        const double s2 = sigma * sigma;
        return b * s2 / std::pow(dk * dk + s2, 1.5);
    }
    // Gatheral butterfly no-arbitrage density g(k) >= 0.
    double butterfly_g(double k) const {
        const double wk = w(k);
        if (wk <= 0.0) return -1.0;
        const double wp = dw_dk(k);
        const double wpp = d2w_dk2(k);
        const double term1 = std::pow(1.0 - (k * wp) / (2.0 * wk), 2.0);
        const double term2 = 0.25 * wp * wp * (1.0 / wk + 0.25);
        return term1 - term2 + 0.5 * wpp;
    }
};

// SSVI surface: w(k, theta) = 0.5*theta*(1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))
// with power-law phi(theta) = eta / theta^gamma.
struct SSVIParams {
    double rho{-0.5};
    double eta{0.8};
    double gamma{0.5};

    double phi(double theta) const { return eta / std::pow(theta, gamma); }
    double w(double k, double theta) const {
        const double pk = phi(theta) * k;
        return 0.5 * theta * (1.0 + rho * pk + std::sqrt((pk + rho) * (pk + rho) + (1.0 - rho * rho)));
    }
    bool butterfly_ok(double theta) const {
        return theta * phi(theta) * (1.0 + std::fabs(rho)) < 4.0 && std::fabs(rho) < 1.0;
    }
};

// Dupire local volatility from smooth total variance w(k, T) & derivatives.
inline double dupire_local_vol(double k, double w, double dw_dk, double d2w_dk2, double dw_dT) {
    if (w <= 0.0 || dw_dT < 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double denom = 1.0 - (k / w) * dw_dk
                         + 0.25 * (-0.25 - 1.0 / w + (k * k) / (w * w)) * dw_dk * dw_dk
                         + 0.5 * d2w_dk2;
    if (denom <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(dw_dT / denom);
}

// Crank-Nicolson PDE American option pricer (uniform log-spot grid + projected SOR).
inline double crank_nicolson_american(
    double S0, double K, double T, double r, double q, double sigma, OptionType opt,
    int n_space = 160, int n_time = 160, double n_std = 5.0) {
    validate_bs_inputs(S0, K, T, sigma, opt);
    const double sgn = (opt == OptionType::CALL) ? 1.0 : -1.0;
    if (T == 0.0) return std::max(0.0, sgn * (S0 - K));

    const double span = std::max(1.5, n_std * sigma * std::sqrt(T));
    const double x_min = -span;
    const double x_max = span;
    const double dx = (x_max - x_min) / static_cast<double>(n_space);
    const double dt = T / static_cast<double>(n_time);
    const double sig2 = sigma * sigma;
    const double mu = r - q - 0.5 * sig2;

    std::vector<double> S(n_space + 1), payoff(n_space + 1), V(n_space + 1);
    for (int i = 0; i <= n_space; ++i) {
        S[i] = K * std::exp(x_min + i * dx);
        payoff[i] = std::max(0.0, sgn * (S[i] - K));
        V[i] = payoff[i];
    }

    const double a = 0.25 * dt * (sig2 / (dx * dx) - mu / dx);
    const double b = -0.5 * dt * (sig2 / (dx * dx) + r);
    const double c = 0.25 * dt * (sig2 / (dx * dx) + mu / dx);

    std::vector<double> rhs(n_space + 1), nextV(n_space + 1);
    const double omega = 1.2;

    for (int step = 0; step < n_time; ++step) {
        const double t_rem = (step + 1) * dt;
        const double bc_lo = (opt == OptionType::CALL) ? 0.0 : std::max(0.0, K - S[0]);
        const double bc_hi = (opt == OptionType::CALL)
                                 ? std::max(0.0, S[n_space] * std::exp(-q * t_rem) - K * std::exp(-r * t_rem))
                                 : 0.0;
        for (int i = 1; i < n_space; ++i) {
            rhs[i] = a * V[i - 1] + (1.0 + b) * V[i] + c * V[i + 1];
        }
        rhs[1] += a * bc_lo;
        rhs[n_space - 1] += c * bc_hi;

        nextV = V;
        nextV[0] = bc_lo;
        nextV[n_space] = bc_hi;
        for (int sor = 0; sor < 40; ++sor) {
            double max_err = 0.0;
            for (int i = 1; i < n_space; ++i) {
                const double gs = (rhs[i] + a * nextV[i - 1] + c * nextV[i + 1]) / (1.0 - b);
                const double cand = std::max(payoff[i], (1.0 - omega) * nextV[i] + omega * gs);
                max_err = std::max(max_err, std::fabs(cand - nextV[i]));
                nextV[i] = cand;
            }
            if (max_err < 1e-8) break;
        }
        V.swap(nextV);
    }

    const double x0 = std::log(S0 / K);
    const double pos = (x0 - x_min) / dx;
    const int idx = std::clamp(static_cast<int>(std::floor(pos)), 0, n_space - 1);
    const double w = std::clamp(pos - idx, 0.0, 1.0);
    return (1.0 - w) * V[idx] + w * V[idx + 1];
}

// Longstaff-Schwartz (2001) Monte Carlo American option pricer (seeded, Laguerre basis).
inline std::pair<double, double> longstaff_schwartz_american(
    double S0, double K, double T, double r, double q, double sigma, OptionType opt,
    int n_paths = 16000, int n_steps = 40, uint64_t seed = 42) {
    validate_bs_inputs(S0, K, T, sigma, opt);
    const double sgn = (opt == OptionType::CALL) ? 1.0 : -1.0;
    if (T == 0.0) return {std::max(0.0, sgn * (S0 - K)), 0.0};
    if (n_paths % 2 != 0) ++n_paths;

    const double dt = T / static_cast<double>(n_steps);
    const double drift = (r - q - 0.5 * sigma * sigma) * dt;
    const double vol_sqrt = sigma * std::sqrt(dt);
    const double df = std::exp(-r * dt);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> z_dist(0.0, 1.0);

    std::vector<double> paths(static_cast<size_t>(n_paths) * (n_steps + 1));
    auto P = [&](int p, int s) -> double& { return paths[static_cast<size_t>(p) * (n_steps + 1) + s]; };
    for (int p = 0; p < n_paths; p += 2) {
        P(p, 0) = S0;
        P(p + 1, 0) = S0;
        for (int s = 1; s <= n_steps; ++s) {
            const double z = z_dist(rng);
            P(p, s) = P(p, s - 1) * std::exp(drift + vol_sqrt * z);
            P(p + 1, s) = P(p + 1, s - 1) * std::exp(drift - vol_sqrt * z);
        }
    }

    std::vector<double> cf(n_paths);
    for (int p = 0; p < n_paths; ++p) cf[p] = std::max(0.0, sgn * (P(p, n_steps) - K));

    auto solve4 = [](std::array<std::array<double, 5>, 4>& A, std::array<double, 4>& x) {
        for (int i = 0; i < 4; ++i) {
            int piv = i;
            for (int r0 = i + 1; r0 < 4; ++r0)
                if (std::fabs(A[r0][i]) > std::fabs(A[piv][i])) piv = r0;
            std::swap(A[i], A[piv]);
            const double d = A[i][i];
            if (std::fabs(d) < 1e-12) { x.fill(0.0); return false; }
            for (int j = i; j < 5; ++j) A[i][j] /= d;
            for (int r0 = 0; r0 < 4; ++r0) {
                if (r0 == i) continue;
                const double f = A[r0][i];
                for (int j = i; j < 5; ++j) A[r0][j] -= f * A[i][j];
            }
        }
        for (int i = 0; i < 4; ++i) x[i] = A[i][4];
        return true;
    };

    for (int s = n_steps - 1; s >= 1; --s) {
        for (int p = 0; p < n_paths; ++p) cf[p] *= df;
        std::array<std::array<double, 5>, 4> A{};
        std::vector<int> itm;
        itm.reserve(n_paths);
        for (int p = 0; p < n_paths; ++p) {
            const double intr = std::max(0.0, sgn * (P(p, s) - K));
            if (intr > 0.0) {
                itm.push_back(p);
                const double x = P(p, s) / K;
                const double ex = std::exp(-0.5 * x);
                const std::array<double, 4> phi{1.0, ex, ex * (1.0 - x), ex * (1.0 - 2.0 * x + 0.5 * x * x)};
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) A[i][j] += phi[i] * phi[j];
                    A[i][4] += phi[i] * cf[p];
                }
            }
        }
        if (itm.size() < 16) continue;
        std::array<double, 4> beta{};
        if (!solve4(A, beta)) continue;
        for (int p : itm) {
            const double x = P(p, s) / K;
            const double ex = std::exp(-0.5 * x);
            const std::array<double, 4> phi{1.0, ex, ex * (1.0 - x), ex * (1.0 - 2.0 * x + 0.5 * x * x)};
            double cont = 0.0;
            for (int i = 0; i < 4; ++i) cont += beta[i] * phi[i];
            const double intr = std::max(0.0, sgn * (P(p, s) - K));
            if (intr > cont) cf[p] = intr;
        }
    }

    double sum = 0.0;
    for (int p = 0; p < n_paths; ++p) { cf[p] *= df; sum += cf[p]; }
    const double mean = sum / static_cast<double>(n_paths);
    double var = 0.0;
    for (double v : cf) var += (v - mean) * (v - mean);
    const double se = std::sqrt(var / static_cast<double>(n_paths * std::max(1, n_paths - 1)));
    return {mean, se};
}

// Hedge PnL attribution (accepts liquidity cost in bps from Phase 05 MicroBook).
struct HedgeAttribution {
    double delta_pnl{0.0};
    double gamma_pnl{0.0};
    double theta_pnl{0.0};
    double vega_pnl{0.0};
    double tx_cost{0.0};
    double total_explained{0.0};
};

inline HedgeAttribution attribute_hedge_pnl(
    const BSResult& g, double dS, double dt_years, double dSigma, double S_mid,
    double hedge_qty_change, double liq_cost_bps) {
    HedgeAttribution h;
    h.delta_pnl = g.delta * dS;
    h.gamma_pnl = 0.5 * g.gamma * dS * dS;
    h.theta_pnl = g.theta * dt_years;
    h.vega_pnl = g.vega * dSigma;
    h.tx_cost = std::fabs(hedge_qty_change) * S_mid * (liq_cost_bps * 1e-4);
    h.total_explained = h.delta_pnl + h.gamma_pnl + h.theta_pnl + h.vega_pnl - h.tx_cost;
    return h;
}

inline Valuation make_valuation(
    int64_t ts_asof_ns, const std::string& instrument_id, double S, double K, double T,
    double r, double q, double sigma, OptionType opt, const std::string& theta_id) {
    Valuation v;
    v.ts_asof_ns = ts_asof_ns;
    v.instrument_id = instrument_id;
    v.measure = 'Q';
    v.forward = S * std::exp((r - q) * T);
    v.discount_factor = std::exp(-r * T);
    v.implied_vol = sigma;
    v.theta_id = theta_id;
    try {
        const BSResult res = black_scholes(S, K, T, r, q, sigma, opt);
        v.fair_price = res.price;
        v.delta = res.delta;
        v.gamma = res.gamma;
        v.vega = res.vega;
        v.theta_greek = res.theta;
        v.missing_mask = 0u;
    } catch (...) {
        v.missing_mask = 1u;
    }
    return v;
}

}  // namespace aurora::optionforge
