#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../contracts/contracts.hpp"

namespace aurora::stochsim {

// Event record for point-process dynamics (P measure).
// Simultaneous events (dt == 0) are handled explicitly via deterministic order_index;
// time is double seconds relative to session start t = 0, right-censored at horizon T.
struct PointEvent {
    double t{0.0};
    int dim{0};
    int liq_state{0};  // 0 = deep book, 1 = thin book (for H1 liquidity-conditioned Hawkes)
};

// 1D exponential Hawkes parameters: lambda(t) = mu + sum_{t_k < t} alpha * exp(-beta * (t - t_k)).
// Branching ratio K = alpha / beta. Stationary iff K < 1 (linear stationary Hawkes ONLY).
struct Hawkes1DParams {
    double mu{0.5};
    double alpha{0.4};
    double beta{1.0};

    double branching_ratio() const { return alpha / beta; }
    bool is_stationary() const { return mu > 0.0 && alpha >= 0.0 && beta > 0.0 && branching_ratio() < 1.0; }
    double stationary_mean() const {
        return is_stationary() ? mu / (1.0 - branching_ratio())
                               : std::numeric_limits<double>::quiet_NaN();
    }
};

struct Hawkes1DEval {
    double log_lik{0.0};
    double d_mu{0.0};
    double d_alpha{0.0};
    double d_beta{0.0};
    std::vector<double> residuals;  // Time-rescaled inter-arrival integrals tau_k ~ Exp(1)
};

// O(N) exact recursive log-likelihood, analytic gradients, and Papangelou/Meyer time-rescaled residuals.
inline Hawkes1DEval eval_hawkes_1d(const std::vector<double>& times, double T, const Hawkes1DParams& p) {
    if (p.mu <= 0.0 || p.alpha < 0.0 || p.beta <= 0.0) {
        throw std::invalid_argument("Invalid Hawkes1DParams");
    }
    Hawkes1DEval out;
    out.residuals.reserve(times.size());

    double R = 0.0;        // R_pre(k) = sum_{j < k} exp(-beta * (t_k - t_j))
    double dR_db = 0.0;    // d R_pre(k) / d beta
    double prev_t = 0.0;
    double sum_1 = 0.0;
    double sum_R = 0.0;
    double sum_dRb = 0.0;
    double tail_int = 0.0;
    double tail_dt = 0.0;

    for (size_t k = 0; k < times.size(); ++k) {
        const double tk = times[k];
        if (tk < 0.0 || tk > T) continue;
        const double dt = (k == 0) ? tk : std::max(0.0, tk - prev_t);
        const double R_post_prev = (k == 0) ? 0.0 : (R + 1.0);

        // Compensator increment integral_{prev_t}^{tk} lambda(s) ds
        const double ex = std::exp(-p.beta * dt);
        const double tau = p.mu * dt + (p.alpha / p.beta) * R_post_prev * (1.0 - ex);
        out.residuals.push_back(tau);

        if (k > 0) {
            dR_db = ex * (dR_db - dt * (1.0 + R));
            R = ex * (1.0 + R);
        }
        const double lam = p.mu + p.alpha * R;
        out.log_lik += std::log(std::max(lam, 1e-18));
        sum_1 += 1.0 / std::max(lam, 1e-18);
        sum_R += R / std::max(lam, 1e-18);
        sum_dRb += (p.alpha / std::max(lam, 1e-18)) * dR_db;

        const double rem = T - tk;
        const double er = std::exp(-p.beta * rem);
        tail_int += (1.0 - er);
        tail_dt += rem * er;
        prev_t = tk;
    }

    out.log_lik -= p.mu * T + (p.alpha / p.beta) * tail_int;
    out.d_mu = sum_1 - T;
    out.d_alpha = sum_R - tail_int / p.beta;
    out.d_beta = sum_dRb + (p.alpha / (p.beta * p.beta)) * tail_int - (p.alpha / p.beta) * tail_dt;
    return out;
}

// Seeded Ogata modified thinning simulator for 1D exponential Hawkes (SYNTHETIC paths).
inline std::vector<double> simulate_hawkes_1d(double T, const Hawkes1DParams& p, uint64_t seed) {
    if (p.mu <= 0.0 || p.alpha < 0.0 || p.beta <= 0.0) {
        throw std::invalid_argument("Invalid Hawkes1DParams for simulation");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> times;
    double t = 0.0;
    double R = 0.0;  // post-event excitation state

    while (t < T) {
        const double lam_bar = p.mu + p.alpha * R;
        const double dt = -std::log(std::max(u(rng), 1e-15)) / std::max(lam_bar, 1e-15);
        t += dt;
        if (t >= T) break;
        const double ex = std::exp(-p.beta * dt);
        const double lam_t = p.mu + p.alpha * R * ex;
        if (u(rng) * lam_bar <= lam_t) {
            times.push_back(t);
            R = R * ex + 1.0;
        } else {
            R = R * ex;
        }
    }
    return times;
}

struct FitResult1D {
    Hawkes1DParams params;
    double log_lik{0.0};
    double poisson_log_lik{0.0};
    bool converged{false};
    bool sparse_warning{false};
    bool near_critical_warning{false};
};

// Multi-start constrained MLE (log-parameterization ensures mu>0, alpha>=0, beta>0).
// Enforces linear stability cap K = alpha/beta <= 0.985 unless data push near boundary (flags warning).
inline FitResult1D fit_hawkes_1d_mle(const std::vector<double>& times, double T, int max_iter = 250) {
    FitResult1D best;
    const double n = static_cast<double>(times.size());
    if (times.size() < 5 || T <= 0.0) {
        best.params = {std::max(n / std::max(T, 1.0), 1e-4), 0.0, 1.0};
        best.sparse_warning = true;
        best.log_lik = (n > 0.0) ? (n * std::log(best.params.mu) - best.params.mu * T) : 0.0;
        best.poisson_log_lik = best.log_lik;
        return best;
    }

    const double rate = n / T;
    const double mu_pois = rate;
    best.poisson_log_lik = n * std::log(mu_pois) - mu_pois * T;
    best.log_lik = -std::numeric_limits<double>::infinity();
    best.sparse_warning = (times.size() < 20);

    const std::vector<Hawkes1DParams> starts = {
        {0.5 * rate, 0.3 * rate, 1.5 * rate},
        {0.6 * rate, 0.5, 1.5},
        {0.4 * rate, 0.8, 2.0},
    };

    for (const auto& s0 : starts) {
        double lm = std::log(std::max(s0.mu, 1e-4));
        double la = std::log(std::max(s0.alpha, 1e-4));
        double lb = std::log(std::max(s0.beta, 1e-3));
        double lr = 0.05;
        double prev_ll = -std::numeric_limits<double>::infinity();

        for (int it = 0; it < max_iter; ++it) {
            Hawkes1DParams p{std::exp(lm), std::exp(la), std::exp(lb)};
            if (p.branching_ratio() > 0.985) {
                la = std::log(0.985 * p.beta);
                p.alpha = std::exp(la);
            }
            const auto ev = eval_hawkes_1d(times, T, p);
            if (!std::isfinite(ev.log_lik)) break;

            // Chain rule for log-params
            double gm = ev.d_mu * p.mu;
            double ga = ev.d_alpha * p.alpha;
            double gb = ev.d_beta * p.beta;
            const double gnorm = std::sqrt(gm * gm + ga * ga + gb * gb);
            if (gnorm < 1e-4) {
                prev_ll = ev.log_lik;
                break;
            }
            gm /= gnorm; ga /= gnorm; gb /= gnorm;

            // Backtracking line search
            bool accepted = false;
            double step = lr;
            for (int ls = 0; ls < 12; ++ls) {
                const double nlm = std::clamp(lm + step * gm, -10.0, 10.0);
                double nla = std::clamp(la + step * ga, -10.0, 10.0);
                const double nlb = std::clamp(lb + step * gb, -6.0, 10.0);
                if (std::exp(nla - nlb) > 0.985) nla = nlb + std::log(0.985);
                Hawkes1DParams np{std::exp(nlm), std::exp(nla), std::exp(nlb)};
                const double nll = eval_hawkes_1d(times, T, np).log_lik;
                if (std::isfinite(nll) && nll > ev.log_lik) {
                    lm = nlm; la = nla; lb = nlb;
                    prev_ll = nll;
                    lr = std::min(step * 1.25, 0.5);
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if (!accepted) {
                prev_ll = ev.log_lik;
                break;
            }
            if (std::fabs(prev_ll - ev.log_lik) < 1e-6) break;
        }

        Hawkes1DParams pf{std::exp(lm), std::exp(la), std::exp(lb)};
        if (pf.branching_ratio() > 0.985) pf.alpha = 0.985 * pf.beta;
        if (prev_ll > best.log_lik) {
            best.params = pf;
            best.log_lik = prev_ll;
            best.converged = true;
        }
    }
    best.near_critical_warning = (best.params.branching_ratio() >= 0.90);
    return best;
}

// Multivariate d=2 exponential Hawkes (buy/sell self & cross excitation).
// Stationary mean lambda_bar = (I - K)^(-1) * mu when rho(K) < 1.
struct Hawkes2DParams {
    double mu[2]{0.3, 0.3};
    double alpha[2][2]{{0.3, 0.1}, {0.1, 0.3}};
    double beta[2][2]{{1.0, 1.0}, {1.0, 1.0}};

    void branching_matrix(double K[2][2]) const {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                K[i][j] = alpha[i][j] / beta[i][j];
    }

    double spectral_radius() const {
        double K[2][2];
        branching_matrix(K);
        const double tr = K[0][0] + K[1][1];
        const double det = K[0][0] * K[1][1] - K[0][1] * K[1][0];
        const double disc = tr * tr - 4.0 * det;
        if (disc >= 0.0) {
            const double sq = std::sqrt(disc);
            return std::max(std::fabs(0.5 * (tr + sq)), std::fabs(0.5 * (tr - sq)));
        }
        return std::sqrt(std::max(0.0, det));
    }

    std::pair<double, double> stationary_mean() const {
        if (spectral_radius() >= 1.0) {
            return {std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::quiet_NaN()};
        }
        double K[2][2];
        branching_matrix(K);
        const double a = 1.0 - K[0][0], b = -K[0][1];
        const double c = -K[1][0], d = 1.0 - K[1][1];
        const double det = a * d - b * c;
        return {(d * mu[0] - b * mu[1]) / det, (-c * mu[0] + a * mu[1]) / det};
    }
};

// Seeded 2D Ogata thinning simulator (SYNTHETIC).
inline std::vector<PointEvent> simulate_hawkes_2d(double T, const Hawkes2DParams& p, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<PointEvent> events;
    double R[2][2]{{0.0, 0.0}, {0.0, 0.0}};
    double t = 0.0;

    while (t < T) {
        const double lam0_bar = p.mu[0] + p.alpha[0][0] * R[0][0] + p.alpha[0][1] * R[0][1];
        const double lam1_bar = p.mu[1] + p.alpha[1][0] * R[1][0] + p.alpha[1][1] * R[1][1];
        const double tot_bar = lam0_bar + lam1_bar;
        const double dt = -std::log(std::max(u(rng), 1e-15)) / std::max(tot_bar, 1e-15);
        t += dt;
        if (t >= T) break;

        double Rn[2][2];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                Rn[i][j] = R[i][j] * std::exp(-p.beta[i][j] * dt);

        const double lam0 = p.mu[0] + p.alpha[0][0] * Rn[0][0] + p.alpha[0][1] * Rn[0][1];
        const double lam1 = p.mu[1] + p.alpha[1][0] * Rn[1][0] + p.alpha[1][1] * Rn[1][1];
        const double draw = u(rng) * tot_bar;

        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                R[i][j] = Rn[i][j];

        if (draw <= lam0) {
            events.push_back({t, 0, 0});
            R[0][0] += 1.0;
            R[1][0] += 1.0;
        } else if (draw <= lam0 + lam1) {
            events.push_back({t, 1, 0});
            R[0][1] += 1.0;
            R[1][1] += 1.0;
        }
    }
    return events;
}

// H1 Liquidity-conditioned 1D Hawkes: alpha depends on piecewise-constant L_t in {0=deep, 1=thin}.
// NOTE: rho(K) < 1 guarantees stationarity ONLY for linear stationary Hawkes; for state-dependent
// K(L_t), local rho_thin may transiently exceed 1 without global explosion if dwell time is bounded.
struct LiqHawkesParams {
    double mu{0.5};
    double alpha_deep{0.25};
    double alpha_thin{0.75};
    double beta{1.0};

    double rho_deep() const { return alpha_deep / beta; }
    double rho_thin() const { return alpha_thin / beta; }
};

inline double eval_liq_hawkes_ll(const std::vector<PointEvent>& events, double T, const LiqHawkesParams& p) {
    double R = 0.0;
    double prev_t = 0.0;
    int prev_l = 0;
    double ll = 0.0;
    for (size_t k = 0; k < events.size(); ++k) {
        const double tk = events[k].t;
        if (tk < 0.0 || tk > T) continue;
        const double dt = (k == 0) ? tk : std::max(0.0, tk - prev_t);
        const double a_prev = (prev_l == 0) ? p.alpha_deep : p.alpha_thin;
        const double R_post_prev = (k == 0) ? 0.0 : (R + 1.0);
        const double ex = std::exp(-p.beta * dt);
        ll -= p.mu * dt + (a_prev / p.beta) * R_post_prev * (1.0 - ex);
        if (k > 0) R = ex * (1.0 + R);
        const double a_cur = (events[k].liq_state == 0) ? p.alpha_deep : p.alpha_thin;
        ll += std::log(std::max(p.mu + a_cur * R, 1e-18));
        prev_t = tk;
        prev_l = events[k].liq_state;
    }
    const double dt_end = std::max(0.0, T - prev_t);
    const double a_end = (prev_l == 0) ? p.alpha_deep : p.alpha_thin;
    const double R_post_end = events.empty() ? 0.0 : (R + 1.0);
    ll -= p.mu * dt_end + (a_end / p.beta) * R_post_end * (1.0 - std::exp(-p.beta * dt_end));
    return ll;
}

// Residual diagnostics: KS statistic vs Exp(1) and lag-1 autocorrelation.
struct ResidualDiagnostics {
    double ks_exp1{0.0};
    double lag1_autocorr{0.0};
    double mean_tau{0.0};
};

inline ResidualDiagnostics residual_diagnostics(const std::vector<double>& tau) {
    ResidualDiagnostics d;
    if (tau.size() < 2) return d;
    const size_t n = tau.size();
    std::vector<double> u;
    u.reserve(n);
    double sum = 0.0;
    for (double x : tau) {
        sum += x;
        u.push_back(1.0 - std::exp(-std::max(0.0, x)));
    }
    d.mean_tau = sum / static_cast<double>(n);

    // Lag-1 autocorrelation of tau
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = tau[i] - d.mean_tau;
        den += dx * dx;
        if (i > 0) num += dx * (tau[i - 1] - d.mean_tau);
    }
    d.lag1_autocorr = (den > 0.0) ? (num / den) : 0.0;

    // One-sample KS statistic of u against Uniform(0,1)
    std::sort(u.begin(), u.end());
    double ks = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double fi = static_cast<double>(i + 1) / static_cast<double>(n);
        const double f0 = static_cast<double>(i) / static_cast<double>(n);
        ks = std::max(ks, std::max(std::fabs(fi - u[i]), std::fabs(u[i] - f0)));
    }
    d.ks_exp1 = ks;
    return d;
}

// Forward-only 2-state Hamilton/HMM filtered regime probabilities R_t (strictly NO backward smoothing).
class RegimeFilter2State {
public:
    RegimeFilter2State(double p00, double p11, double mu0, double sd0, double mu1, double sd1)
        : p00_(p00), p11_(p11), mu0_(mu0), sd0_(sd0), mu1_(mu1), sd1_(sd1) {}

    std::pair<double, double> update(double obs) {
        // Predict step (forward only)
        const double pred0 = prob0_ * p00_ + prob1_ * (1.0 - p11_);
        const double pred1 = prob0_ * (1.0 - p00_) + prob1_ * p11_;
        // Gaussian likelihoods
        const double l0 = std::exp(-0.5 * std::pow((obs - mu0_) / sd0_, 2.0)) / sd0_;
        const double l1 = std::exp(-0.5 * std::pow((obs - mu1_) / sd1_, 2.0)) / sd1_;
        const double w0 = pred0 * l0;
        const double w1 = pred1 * l1;
        const double norm = w0 + w1;
        if (norm > 0.0) {
            prob0_ = w0 / norm;
            prob1_ = w1 / norm;
        }
        return {prob0_, prob1_};
    }

private:
    double p00_, p11_, mu0_, sd0_, mu1_, sd1_;
    double prob0_{0.5};
    double prob1_{0.5};
};

// Bounded Monte Carlo scenario summary for count N_T with standard error.
struct ScenarioSummary {
    int n_paths{0};
    double mean_count{0.0};
    double mc_se{0.0};
};

inline ScenarioSummary run_hawkes_scenarios(double T, const Hawkes1DParams& p, int n_paths, uint64_t base_seed) {
    ScenarioSummary s;
    s.n_paths = n_paths;
    std::vector<double> counts;
    counts.reserve(n_paths);
    double sum = 0.0;
    for (int i = 0; i < n_paths; ++i) {
        const auto path = simulate_hawkes_1d(T, p, base_seed + static_cast<uint64_t>(i));
        const double c = static_cast<double>(path.size());
        counts.push_back(c);
        sum += c;
    }
    s.mean_count = sum / static_cast<double>(n_paths);
    double var = 0.0;
    for (double c : counts) var += (c - s.mean_count) * (c - s.mean_count);
    var /= static_cast<double>(std::max(1, n_paths - 1));
    s.mc_se = std::sqrt(var / static_cast<double>(n_paths));
    return s;
}

}  // namespace aurora::stochsim
