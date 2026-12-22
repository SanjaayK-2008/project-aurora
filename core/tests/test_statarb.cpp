#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "../statarb/statarb.hpp"

using namespace aurora::statarb;

int main() {
    // 1. Kalman hedge ratio recovery on synthetic cointegrated pair (beta_true = 1.5)
    std::mt19937_64 rng(42);
    std::normal_distribution<double> z(0.0, 1.0);
    KalmanHedgeFilter kf(1e-4, 1e-2, 1.0);
    double x = 100.0;
    double spread = 0.0;
    std::vector<double> spreads;
    for (int t = 0; t < 400; ++t) {
        x += 0.5 * z(rng);
        spread = 0.85 * spread + 0.3 * z(rng);  // OU phi = 0.85 -> kappa ~ 0.1625, hl ~ 4.27
        const double y = 2.0 + 1.5 * x + spread;
        kf.update(y, x);
        spreads.push_back(spread);
    }
    assert(std::fabs(kf.beta() - 1.5) < 0.08);

    // 2. OU AR(1) fit & half-life recovery vs closed form
    OUParams ou = fit_ou_ar1(spreads, 1.0);
    assert(ou.stationary);
    assert(std::fabs(ou.phi - 0.85) < 0.08);
    assert(std::fabs(ou.half_life - (std::log(2.0) / ou.kappa)) < 1e-10);

    // 3. Negative test: invalid Kalman noise throws
    bool threw = false;
    try {
        KalmanHedgeFilter bad(-1.0, 0.01);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    // 4. Cost-aware & regime-gated spread viability (H2)
    auto ok_dec = evaluate_spread_entry(2.5, ou, 0.1, 0.0005, 0.0001);
    assert(ok_dec.viable && ok_dec.target_side == -1);
    auto high_cost = evaluate_spread_entry(2.5, ou, 0.1, 0.5, 0.5);
    assert(!high_cost.viable && high_cost.target_side == 0);
    auto stressed = evaluate_spread_entry(2.5, ou, 0.95, 0.0005, 0.0001);
    assert(!stressed.viable && stressed.target_side == 0);

    // 5. Shrinkage covariance portfolio weights sum to 1
    auto [w1, w2] = min_var_weights_2x2(0.04, 0.09, 0.01, 0.25);
    assert(std::fabs((w1 + w2) - 1.0) < 1e-12 && w1 > w2);

    // 6. Forecast emit (P measure)
    auto fc = make_spread_forecast(1000, 1000000000LL, "BTC_ETH_SPREAD", 2.0, ou, "ou_v1");
    assert(fc.measure == 'P' && fc.spread_mean_rev < 0.0);

    std::cout << "STATARB_PASS beta=" << kf.beta() << " phi=" << ou.phi
              << " hl=" << ou.half_life << " w1=" << w1 << "\n";
    return 0;
}
