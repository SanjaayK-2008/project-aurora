#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../contracts/contracts.hpp"

namespace aurora::statarb {

// Online 2D Kalman state-space filter for dynamic hedge ratio:
//   y_t = alpha_t + beta_t * x_t + eps_t,   eps_t ~ N(0, R)
//   [alpha_t, beta_t]' = [alpha_{t-1}, beta_{t-1}]' + w_t,   w_t ~ N(0, Q*I)
// Strictly causal; throws on invalid R <= 0 or Q < 0.
class KalmanHedgeFilter {
public:
    KalmanHedgeFilter(double q_var = 1e-4, double r_var = 1e-2, double init_beta = 1.0)
        : q_(q_var), r_(r_var), alpha_(0.0), beta_(init_beta) {
        if (q_var < 0.0 || r_var <= 0.0) {
            throw std::invalid_argument("KalmanHedgeFilter requires q_var >= 0 and r_var > 0");
        }
        P_[0][0] = 1.0; P_[0][1] = 0.0;
        P_[1][0] = 0.0; P_[1][1] = 1.0;
    }

    struct UpdateResult {
        double alpha{0.0};
        double beta{1.0};
        double innovation{0.0};      // spread residual e_t = y_t - (alpha + beta * x_t)
        double innovation_var{0.0};  // S_t = H P H' + R
        double zscore{0.0};
        double log_lik_contrib{0.0};
    };

    UpdateResult update(double y_t, double x_t) {
        if (!std::isfinite(y_t) || !std::isfinite(x_t)) {
            throw std::invalid_argument("Non-finite price observation in KalmanHedgeFilter");
        }
        // Predict covariance P = P + Q*I
        P_[0][0] += q_;
        P_[1][1] += q_;

        // Innovation
        const double pred = alpha_ + beta_ * x_t;
        const double e = y_t - pred;
        const double hp0 = P_[0][0] + x_t * P_[0][1];
        const double hp1 = P_[1][0] + x_t * P_[1][1];
        const double S = hp0 + x_t * hp1 + r_;

        // Kalman gain K = P H' / S
        const double k0 = hp0 / S;
        const double k1 = hp1 / S;

        // State update
        alpha_ += k0 * e;
        beta_ += k1 * e;

        // Covariance update P = (I - K H) P, then restore symmetry lost to cancellation.
        const double p00 = P_[0][0], p01 = P_[0][1], p10 = P_[1][0], p11 = P_[1][1];
        P_[0][0] = p00 - k0 * (p00 + x_t * p10);
        P_[0][1] = p01 - k0 * (p01 + x_t * p11);
        P_[1][0] = p10 - k1 * (p00 + x_t * p10);
        P_[1][1] = p11 - k1 * (p01 + x_t * p11);
        const double sym = 0.5 * (P_[0][1] + P_[1][0]);
        P_[0][1] = sym;
        P_[1][0] = sym;
        if (P_[0][0] < 1e-18) P_[0][0] = 1e-18;
        if (P_[1][1] < 1e-18) P_[1][1] = 1e-18;

        UpdateResult out;
        out.alpha = alpha_;
        out.beta = beta_;
        out.innovation = e;
        out.innovation_var = S;
        out.zscore = e / std::sqrt(std::max(S, 1e-18));
        out.log_lik_contrib = -0.5 * (std::log(2.0 * 3.14159265358979323846 * S) + (e * e) / S);
        return out;
    }

    double alpha() const { return alpha_; }
    double beta() const { return beta_; }

private:
    double q_, r_;
    double alpha_, beta_;
    double P_[2][2]{};
};

// Discrete AR(1) / Ornstein-Uhlenbeck spread parameters with small-sample bias correction.
struct OUParams {
    double mu{0.0};
    double kappa{0.0};      // mean-reversion speed (> 0 iff stationary)
    double sigma{0.0};
    double phi{0.0};        // AR(1) coefficient exp(-kappa*dt)
    double phi_bc{0.0};     // Marriott-Pope / Kendall small-sample bias-corrected phi
    double half_life{std::numeric_limits<double>::infinity()};
    bool stationary{false};
};

inline OUParams fit_ou_ar1(const std::vector<double>& s, double dt = 1.0) {
    if (s.size() < 10 || dt <= 0.0) {
        throw std::invalid_argument("fit_ou_ar1 requires >= 10 observations and dt > 0");
    }
    const size_t n = s.size() - 1;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mx += s[i];
        my += s[i + 1];
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = s[i] - mx;
        num += dx * (s[i + 1] - my);
        den += dx * dx;
    }
    if (den <= 1e-18) throw std::runtime_error("Degenerate zero-variance spread");

    const double phi = num / den;
    // Marriott-Pope / Kendall bias correction: E[phi_hat] ≈ phi - (1 + 3*phi)/n
    const double phi_bc = (phi + 1.0 / static_cast<double>(n)) /
                          std::max(1e-6, 1.0 - 3.0 / static_cast<double>(n));
    const double a = my - phi * mx;

    double rss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = s[i + 1] - (a + phi * s[i]);
        rss += e * e;
    }
    const double var_e = rss / static_cast<double>(std::max<size_t>(1, n - 2));

    OUParams out;
    out.phi = phi;
    out.phi_bc = std::clamp(phi_bc, -0.9999, 0.9999);
    if (phi > 0.0 && phi < 1.0) {
        out.stationary = true;
        out.kappa = -std::log(phi) / dt;
        out.mu = a / (1.0 - phi);
        out.half_life = std::log(2.0) / out.kappa;
        out.sigma = std::sqrt(var_e * 2.0 * out.kappa / std::max(1e-12, 1.0 - phi * phi));
    }
    return out;
}

// Optimal-stopping entry/exit viability (H2: regime & liquidity-conditioned convergence).
struct SpreadDecision {
    int target_side{0};        // -1 short spread, 0 flat, +1 long spread
    double target_weight{0.0}; // bounded by max_weight
    double expected_gain{0.0};
    double round_trip_cost{0.0};
    bool viable{false};
};

inline SpreadDecision evaluate_spread_entry(
    double zscore,
    const OUParams& ou,
    double regime_stress_prob,
    double cost_one_way,       // proportional fee + slippage (e.g. 0.0005 = 5 bps)
    double borrow_cost_hl,     // financing/borrow cost over one half-life
    double entry_z = 1.5,
    double exit_z = 0.25,
    double current_side = 0.0,
    double max_weight = 1.0,
    bool use_regime_gate = true,
    bool use_cost_gate = true) {
    SpreadDecision d;
    if (!ou.stationary || ou.kappa <= 0.0 || !std::isfinite(zscore)) return d;

    // Exit rule if already in position
    if (current_side > 0.0 && zscore >= -exit_z) return d;
    if (current_side < 0.0 && zscore <= exit_z) return d;

    const double rt_cost = 2.0 * cost_one_way + borrow_cost_hl;
    d.round_trip_cost = rt_cost;

    // Expected reversion gain over 1 half-life (half of current deviation from equilibrium)
    const double eq_sd = ou.sigma / std::sqrt(2.0 * ou.kappa);
    d.expected_gain = 0.5 * std::fabs(zscore) * eq_sd;

    // Regime gate (H2): scale down or block new entries when stressed regime dominates
    const double reg_scale = use_regime_gate ? std::clamp(1.0 - regime_stress_prob, 0.0, 1.0) : 1.0;
    const bool cost_ok = (!use_cost_gate) || (d.expected_gain > rt_cost);
    d.viable = cost_ok && (reg_scale > 0.2);

    if (std::fabs(zscore) >= entry_z && d.viable) {
        d.target_side = (zscore > 0.0) ? -1 : 1;
        d.target_weight = static_cast<double>(d.target_side) * std::min(max_weight, reg_scale);
    } else if (current_side != 0.0 && d.viable) {
        d.target_side = (current_side > 0.0) ? 1 : -1;
        d.target_weight = current_side;
    }
    return d;
}

// Shrinkage covariance (Ledoit-Wolf constant-variance target) for 2x2 portfolio construction.
inline std::pair<double, double> min_var_weights_2x2(
    double var1, double var2, double cov12, double shrinkage = 0.2) {
    if (var1 <= 0.0 || var2 <= 0.0) {
        throw std::invalid_argument("Variances must be positive");
    }
    shrinkage = std::clamp(shrinkage, 0.0, 1.0);
    const double mu = 0.5 * (var1 + var2);
    const double s11 = (1.0 - shrinkage) * var1 + shrinkage * mu;
    const double s22 = (1.0 - shrinkage) * var2 + shrinkage * mu;
    const double s12 = (1.0 - shrinkage) * cov12;
    const double denom = s11 + s22 - 2.0 * s12;
    if (denom <= 1e-18) return {0.5, 0.5};
    const double w1 = std::clamp((s22 - s12) / denom, 0.0, 1.0);
    return {w1, 1.0 - w1};
}

inline Forecast make_spread_forecast(
    int64_t ts_asof_ns, int64_t horizon_ns, const std::string& instrument_id,
    double spread_val, const OUParams& ou, const std::string& theta_id) {
    Forecast f;
    f.ts_asof_ns = ts_asof_ns;
    f.horizon_ns = horizon_ns;
    f.instrument_id = instrument_id;
    f.measure = 'P';
    const double h_sec = static_cast<double>(horizon_ns) * 1e-9;
    f.spread_mean_rev = ou.stationary
                            ? (ou.mu + (spread_val - ou.mu) * std::exp(-ou.kappa * h_sec) - spread_val)
                            : 0.0;
    f.expected_return = f.spread_mean_rev;
    f.expected_vol = ou.sigma * std::sqrt(std::max(0.0, h_sec));
    const double half_width = 1.959963984540054 * f.expected_vol;
    f.interval_lower = f.expected_return - half_width;
    f.interval_upper = f.expected_return + half_width;
    f.valid = ou.stationary && std::isfinite(f.expected_return) && std::isfinite(f.expected_vol);
    f.validity_reason = f.valid ? "ok" : "nonstationary_or_nonfinite";
    f.theta_id = theta_id;
    return f;
}

}  // namespace aurora::statarb
