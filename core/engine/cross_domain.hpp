#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "../contracts/contracts.hpp"
#include "../optionforge/pricing.hpp"
#include "../statarb/statarb.hpp"
#include "../stochsim/unified_state.hpp"

namespace aurora::integration {

// Ablation switches for Phase 10 cross-domain mathematical links.
struct LinkConfig {
    bool liq_hawkes_to_cost_conv{true};   // Link 1 (P): L_t + rho_local -> slippage c & OU kappa
    bool event_state_to_vol_fcst{true};   // Link 2 (P): lambda_t -> forward realized vol forecast
    bool liq_to_hedge_cost{true};         // Link 3 (P->Q cost boundary): c(L_t) -> option hedge cost
};

struct IntegratedSignals {
    double effective_cost_bps{5.0};
    double adjusted_kappa{0.0};
    double vol_forecast_p{0.25};   // STRICTLY P-measure forecast (never substituted for Q IV)
    statarb::SpreadDecision spread_decision;
    optionforge::HedgeAttribution hedge_attr;
    bool links_active{false};
};

// Evaluates cross-domain mathematical links behind explicit on/off switches using shared contracts.
// Zero duplicated engines: delegates directly to OptionForge and StatArb authoritative headers.
inline IntegratedSignals evaluate_cross_domain(
    const StateEstimate& state,
    const statarb::OUParams& base_ou,
    double spread_zscore,
    double local_rho,           // Hawkes local branching ratio (H1)
    double spread_ticks,        // MicroBook spread (L_t proxy)
    double base_cost_bps,
    const optionforge::BSResult& opt_greeks,
    double dS,
    double dt_years,
    double dSigma,
    double S_mid,
    double hedge_qty_change,
    const LinkConfig& cfg) {
    if (local_rho < 0.0 || base_cost_bps < 0.0 || spread_ticks < 0.0) {
        throw std::invalid_argument("Negative rho, cost, or spread in evaluate_cross_domain");
    }
    IntegratedSignals out;
    out.links_active = cfg.liq_hawkes_to_cost_conv || cfg.event_state_to_vol_fcst || cfg.liq_to_hedge_cost;

    const double stress_prob = (state.R_t.size() >= 2) ? state.R_t[1] : 0.0;
    const double lam = (state.lambda_t.empty()) ? 0.5 : std::max(0.0, state.lambda_t[0]);

    // Link 1 (P): liquidity & excitation -> slippage cost & adjusted OU convergence rate
    statarb::OUParams eff_ou = base_ou;
    out.effective_cost_bps = base_cost_bps;
    if (cfg.liq_hawkes_to_cost_conv) {
        const double liq_mult = 1.0 + 0.5 * std::max(0.0, spread_ticks - 1.0);
        const double exc_mult = 1.0 + 1.5 * std::clamp(local_rho, 0.0, 0.99);
        out.effective_cost_bps = base_cost_bps * liq_mult * exc_mult;
        if (eff_ou.stationary) {
            eff_ou.kappa = base_ou.kappa / (1.0 + 0.8 * stress_prob + 0.3 * std::max(0.0, spread_ticks - 1.0));
            eff_ou.half_life = std::log(2.0) / std::max(1e-9, eff_ou.kappa);
        }
    }
    out.adjusted_kappa = eff_ou.kappa;
    out.spread_decision = statarb::evaluate_spread_entry(
        spread_zscore, eff_ou, stress_prob, out.effective_cost_bps * 1e-4, 0.0001,
        1.5, 0.25, 0.0, 1.0, cfg.liq_hawkes_to_cost_conv, true);

    // Link 2 (P): event intensity -> forward realized vol forecast (STRICTLY P measure)
    const double base_vol = (state.X_t.size() > inference::CH_ATM_VOL) ? state.X_t[inference::CH_ATM_VOL] : 0.25;
    out.vol_forecast_p = cfg.event_state_to_vol_fcst
                             ? base_vol * std::sqrt(std::max(0.1, 0.5 + 0.5 * lam))
                             : base_vol;

    // Link 3 (P->Q cost boundary): liquidity-adjusted execution cost feeds OptionForge hedge PnL
    const double hedge_bps = cfg.liq_to_hedge_cost ? out.effective_cost_bps : base_cost_bps;
    out.hedge_attr = optionforge::attribute_hedge_pnl(
        opt_greeks, dS, dt_years, dSigma, S_mid, hedge_qty_change, hedge_bps);

    return out;
}

}  // namespace aurora::integration
