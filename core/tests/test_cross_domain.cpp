#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "../engine/cross_domain.hpp"

using namespace aurora;
using namespace aurora::inference;
using namespace aurora::integration;

int main() {
    UnifiedStateFilter uf("BTCUSDT-SYNTH");
    const int64_t ts = 1000000000LL;
    uf.update_channel({CH_HAWKES_LAMBDA, ts, 2.5, 0.05});
    uf.update_channel({CH_ATM_VOL, ts, 0.40, 0.01});
    uf.set_regime_probs(0.25, 0.75);  // stressed regime
    StateEstimate st = uf.emit(ts);

    statarb::OUParams ou;
    ou.stationary = true;
    ou.kappa = 0.2;
    ou.sigma = 0.3;
    ou.mu = 0.0;
    ou.half_life = std::log(2.0) / ou.kappa;

    auto opt = optionforge::black_scholes(100.0, 100.0, 1.0, 0.05, 0.0, 0.4, OptionType::CALL);

    // Compare links ON vs OFF (ablation)
    LinkConfig off{false, false, false};
    LinkConfig on{true, true, true};
    auto sig_off = evaluate_cross_domain(st, ou, 2.2, 0.85, 3.0, 5.0, opt, 1.0, 1.0 / 365.0, 0.01, 100.0, 0.1, off);
    auto sig_on = evaluate_cross_domain(st, ou, 2.2, 0.85, 3.0, 5.0, opt, 1.0, 1.0 / 365.0, 0.01, 100.0, 0.1, on);

    assert(!sig_off.links_active && sig_on.links_active);
    assert(sig_on.effective_cost_bps > sig_off.effective_cost_bps);
    assert(sig_on.adjusted_kappa < sig_off.adjusted_kappa);
    assert(sig_on.vol_forecast_p > sig_off.vol_forecast_p);
    assert(sig_on.hedge_attr.tx_cost > sig_off.hedge_attr.tx_cost);

    // Negative control: invalid negative rho throws
    bool threw = false;
    try {
        (void)evaluate_cross_domain(st, ou, 2.2, -0.1, 1.0, 5.0, opt, 0.0, 0.01, 0.0, 100.0, 0.0, on);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    std::cout << "CROSS_DOMAIN_PASS cost_off=" << sig_off.effective_cost_bps
              << " cost_on=" << sig_on.effective_cost_bps
              << " vol_off=" << sig_off.vol_forecast_p
              << " vol_on=" << sig_on.vol_forecast_p << "\n";
    return 0;
}
