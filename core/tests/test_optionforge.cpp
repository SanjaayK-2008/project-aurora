#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "../optionforge/pricing.hpp"

using namespace aurora;
using namespace aurora::optionforge;

int main() {
    const double S = 100.0, K = 100.0, T = 1.0, r = 0.05, q = 0.01, sig = 0.25;

    // 1. BS put-call parity, bounds, monotonicity, convexity
    const BSResult c = black_scholes(S, K, T, r, q, sig, OptionType::CALL);
    const BSResult p = black_scholes(S, K, T, r, q, sig, OptionType::PUT);
    const double parity_err = std::fabs((c.price - p.price) - (S * std::exp(-q * T) - K * std::exp(-r * T)));
    assert(parity_err < 1e-10);
    assert(c.price >= std::max(0.0, S * std::exp(-q * T) - K * std::exp(-r * T)) && c.price <= S * std::exp(-q * T));

    const double c_lo = black_scholes(S, 90.0, T, r, q, sig, OptionType::CALL).price;
    const double c_hi = black_scholes(S, 110.0, T, r, q, sig, OptionType::CALL).price;
    assert(c_lo > c.price && c.price > c_hi);  // monotonicity in strike
    assert(0.5 * (c_lo + c_hi) > c.price);     // convexity in strike

    // 2. Analytic Greeks cross-checked by forward-mode AD & central finite differences
    const Dual d_delta = black_scholes_dual({S, 1.0}, K, T, r, q, sig, OptionType::CALL);
    const Dual d_vega = black_scholes_dual(S, K, T, r, q, {sig, 1.0}, OptionType::CALL);
    const Dual d_rho = black_scholes_dual(S, K, T, {r, 1.0}, q, sig, OptionType::CALL);
    assert(std::fabs(d_delta.val - c.price) < 1e-10);
    assert(std::fabs(d_delta.dot - c.delta) < 1e-10);
    assert(std::fabs(d_vega.dot - c.vega) < 1e-10);
    assert(std::fabs(d_rho.dot - c.rho) < 1e-10);

    const double eps = 1e-4;
    const double g_fd = (black_scholes(S + eps, K, T, r, q, sig, OptionType::CALL).price -
                         2.0 * c.price +
                         black_scholes(S - eps, K, T, r, q, sig, OptionType::CALL).price) /
                        (eps * eps);
    assert(std::fabs(g_fd - c.gamma) < 1e-4);

    // 3. Bracketed IV inversion & explicit error on arbitrage-violating price
    const double iv = implied_vol_bs(c.price, S, K, T, r, q, OptionType::CALL);
    assert(std::fabs(iv - sig) < 1e-9);
    bool threw = false;
    try {
        (void)implied_vol_bs(S + 10.0, S, K, T, r, q, OptionType::CALL);
    } catch (const std::domain_error&) {
        threw = true;
    }
    assert(threw);

    // Black-76 discounts the forward payoff once and holds F fixed for rho.
    const auto b76 = black76(S, K, T, r, sig, OptionType::CALL);
    const auto b76_ref = black_scholes(S, K, T, 0.0, 0.0, sig, OptionType::CALL);
    assert(std::fabs(b76.price - std::exp(-r * T) * b76_ref.price) < 1e-10);
    assert(std::fabs(b76.rho + T * b76.price) < 1e-10);

    // 4. Heston matches BS in flat-vol limit (xi -> 0, v0 = theta = sig^2)
    HestonParams hp_bs{sig * sig, 2.0, sig * sig, 1e-3, -0.5};
    const double h_px = heston_price(S, K, T, r, q, hp_bs, OptionType::CALL);
    assert(std::fabs(h_px - c.price) < 0.02);

    // 5. SVI / SSVI no-arbitrage & Dupire local vol
    SVIParams svi{0.02, 0.08, -0.4, 0.0, 0.15};
    assert(svi.butterfly_g(0.0) > 0.0);
    assert(svi.butterfly_g(-0.5) > 0.0 && svi.butterfly_g(0.5) > 0.0);
    SSVIParams ssvi{-0.4, 0.6, 0.5};
    assert(ssvi.butterfly_ok(0.04));
    assert(ssvi.w(0.0, 0.08) > ssvi.w(0.0, 0.04));  // calendar monotonicity
    const double lv = dupire_local_vol(0.0, svi.w(0.0), svi.dw_dk(0.0), svi.d2w_dk2(0.0), 0.04);
    assert(std::isfinite(lv) && lv > 0.0);

    // 6. Crank-Nicolson American Put convergence & Longstaff-Schwartz cross-check
    const double cn_c = crank_nicolson_american(S, K, T, r, 0.0, sig, OptionType::PUT, 80, 80);
    const double cn_f = crank_nicolson_american(S, K, T, r, 0.0, sig, OptionType::PUT, 160, 160);
    const double bs_put_nq = black_scholes(S, K, T, r, 0.0, sig, OptionType::PUT).price;
    assert(cn_f > bs_put_nq);  // early exercise premium > 0
    assert(std::fabs(cn_f - cn_c) < 0.15);

    auto [lsm_px, lsm_se] = longstaff_schwartz_american(S, K, T, r, 0.0, sig, OptionType::PUT, 16000, 40, 42);
    assert(std::fabs(lsm_px - cn_f) < 0.35 + 4.0 * lsm_se);

    // 7. Hedge attribution with Phase 05 liquidity cost (5 bps)
    auto ha = attribute_hedge_pnl(c, 1.0, 1.0 / 365.0, 0.01, S, 0.02, 5.0);
    assert(ha.tx_cost > 0.0 && std::isfinite(ha.total_explained));

    // 8. Canonical Valuation emit
    auto val = make_valuation(1700000000000000000LL, "BTC-20270129-50000-C-SYNTH", S, K, T, r, q, sig, OptionType::CALL, "bs_v1");
    assert(val.measure == 'Q' && val.missing_mask == 0u && std::fabs(val.fair_price - c.price) < 1e-10);

    std::cout << "OPTIONFORGE_PASS parity_err=" << parity_err
              << " ad_delta_err=" << std::fabs(d_delta.dot - c.delta)
              << " heston_err=" << std::fabs(h_px - c.price)
              << " cn_put=" << cn_f << " lsm_put=" << lsm_px << " lsm_se=" << lsm_se
              << " dupire_lv=" << lv << "\n";
    return 0;
}
