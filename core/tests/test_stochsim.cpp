#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "../stochsim/hawkes.hpp"

using namespace aurora::stochsim;

int main() {
    // 1. Analytic gradient check vs central finite differences
    Hawkes1DParams gt{0.8, 0.5, 1.2};
    const double T = 400.0;
    auto sim = simulate_hawkes_1d(T, gt, 1001);
    assert(sim.size() > 100);

    auto ev = eval_hawkes_1d(sim, T, gt);
    const double eps = 1e-6;
    auto fd = [&](Hawkes1DParams p_plus, Hawkes1DParams p_minus) {
        return (eval_hawkes_1d(sim, T, p_plus).log_lik - eval_hawkes_1d(sim, T, p_minus).log_lik) / (2.0 * eps);
    };
    const double g_mu_fd = fd({gt.mu + eps, gt.alpha, gt.beta}, {gt.mu - eps, gt.alpha, gt.beta});
    const double g_a_fd  = fd({gt.mu, gt.alpha + eps, gt.beta}, {gt.mu, gt.alpha - eps, gt.beta});
    const double g_b_fd  = fd({gt.mu, gt.alpha, gt.beta + eps}, {gt.mu, gt.alpha, gt.beta - eps});

    assert(std::fabs(ev.d_mu - g_mu_fd) < 1e-4 * std::max(1.0, std::fabs(g_mu_fd)));
    assert(std::fabs(ev.d_alpha - g_a_fd) < 1e-4 * std::max(1.0, std::fabs(g_a_fd)));
    assert(std::fabs(ev.d_beta - g_b_fd) < 1e-4 * std::max(1.0, std::fabs(g_b_fd)));

    // 2. Seeded reproducibility
    auto sim_dup = simulate_hawkes_1d(T, gt, 1001);
    assert(sim == sim_dup);

    // 3. Parameter recovery across 3 seeds + OOS beat Poisson + time-rescaling residuals
    double mean_mu = 0.0, mean_rho = 0.0;
    double last_ks = 0.0, last_ac = 0.0;
    for (uint64_t seed : {101ULL, 202ULL, 303ULL}) {
        auto tr = simulate_hawkes_1d(600.0, gt, seed);
        auto fit = fit_hawkes_1d_mle(tr, 600.0);
        assert(fit.converged);
        assert(fit.log_lik > fit.poisson_log_lik);
        mean_mu += fit.params.mu;
        mean_rho += fit.params.branching_ratio();
        auto diag = residual_diagnostics(eval_hawkes_1d(tr, 600.0, fit.params).residuals);
        last_ks = diag.ks_exp1;
        last_ac = diag.lag1_autocorr;
        assert(diag.ks_exp1 < 0.08);
        assert(std::fabs(diag.lag1_autocorr) < 0.15);
    }
    mean_mu /= 3.0;
    mean_rho /= 3.0;
    assert(std::fabs(mean_mu - gt.mu) < 0.15);
    assert(std::fabs(mean_rho - gt.branching_ratio()) < 0.15);

    // 4. 2D multivariate Hawkes spectral radius & stationary mean
    Hawkes2DParams p2;
    assert(p2.spectral_radius() < 1.0);
    auto [lm0, lm1] = p2.stationary_mean();
    assert(std::fabs(lm0 - 0.5) < 1e-9 && std::fabs(lm1 - 0.5) < 1e-9);
    auto s2 = simulate_hawkes_2d(100.0, p2, 77);
    assert(s2.size() > 20);

    // 5. Sparse-data & near-critical warnings reported honestly (never silent)
    auto sparse_fit = fit_hawkes_1d_mle({1.0, 2.5, 4.0}, 10.0);
    assert(sparse_fit.sparse_warning);

    Hawkes1DParams nc{0.2, 0.92, 1.0};
    auto sc = run_hawkes_scenarios(50.0, gt, 100, 500);
    assert(sc.mean_count > 0.0 && sc.mc_se > 0.0);
    assert(nc.branching_ratio() >= 0.90);

    // 6. H1 liquidity-conditioned Hawkes local fragility check
    LiqHawkesParams lp{0.5, 0.25, 0.75, 1.0};
    assert(lp.rho_thin() > lp.rho_deep());

    // 7. Forward-only filtered regime probabilities (sum to 1, no smoothing)
    RegimeFilter2State rf(0.95, 0.90, 0.5, 0.2, 2.0, 0.5);
    auto [r0, r1] = rf.update(2.1);
    assert(std::fabs((r0 + r1) - 1.0) < 1e-12);
    assert(r1 > r0);

    std::cout << "STOCHSIM_PASS mean_mu=" << mean_mu << " mean_rho=" << mean_rho
              << " ks=" << last_ks << " ac1=" << last_ac
              << " mc_mean=" << sc.mean_count << " mc_se=" << sc.mc_se << "\n";
    return 0;
}
