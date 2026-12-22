#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "../contracts/contracts.hpp"

namespace aurora::inference {

// Admitted minimal latent state vector X_t (matches Phase 02 aurora_state.json exactly):
//   0: microprice_dev      (MicroBook channel)
//   1: ofi_ema             (MicroBook channel)
//   2: hawkes_intensity    (StochSim channel)
//   3: kalman_hedge_ratio  (StatArb channel)
//   4: spread_zscore       (StatArb channel)
//   5: atm_vol_level       (OptionForge channel)
//   6: vol_skew            (OptionForge channel)
//
// ASSUMPTIONS:
//   - Conditional independence across channel measurement noises given X_t (no double-counting).
//   - Asynchronous arrival updates use exact scalar Kalman update + elapsed-time OU variance growth.
//   - Missing/stale channels inflate variance safely without corrupting other channels.
constexpr int kStateDim = 7;

enum ChannelIdx : int {
    CH_MICROPRICE_DEV = 0,
    CH_OFI_EMA = 1,
    CH_HAWKES_LAMBDA = 2,
    CH_KALMAN_BETA = 3,
    CH_SPREAD_Z = 4,
    CH_ATM_VOL = 5,
    CH_VOL_SKEW = 6
};

struct ChannelObs {
    ChannelIdx channel{CH_MICROPRICE_DEV};
    int64_t ts_recv_ns{0};
    double value{0.0};
    double obs_var{0.01};
};

// One shared online probabilistic state filter fusing all 4 domains into a single StateEstimate.
class UnifiedStateFilter {
public:
    UnifiedStateFilter(std::string instrument_id, std::string theta_id = "unified_v1")
        : instrument_id_(std::move(instrument_id)), theta_id_(std::move(theta_id)) {
        mean_.fill(0.0);
        mean_[CH_KALMAN_BETA] = 1.0;
        mean_[CH_ATM_VOL] = 0.25;
        var_.fill(1.0);
        q_rate_.fill(0.01);
        last_ch_ts_.fill(0);
        prior_mean_ = mean_;
        regime_prob_ = {0.8, 0.2};  // [calm, stressed]
    }

    // Predict forward to t_ns (strictly causal: rejects backward timestamps).
    void predict_to(int64_t t_ns) {
        if (last_ts_ns_ > 0 && t_ns < last_ts_ns_) {
            throw std::invalid_argument("Non-causal timestamp in UnifiedStateFilter::predict_to");
        }
        if (last_ts_ns_ == 0) {
            last_ts_ns_ = t_ns;
            return;
        }
        const double dt_s = static_cast<double>(t_ns - last_ts_ns_) * 1e-9;
        if (dt_s <= 0.0) return;
        const double decay = std::exp(-0.05 * dt_s);
        for (int i = 0; i < kStateDim; ++i) {
            mean_[i] = prior_mean_[i] + decay * (mean_[i] - prior_mean_[i]);
            // Exact variance propagation for dX = -0.05 (X - prior) dt + sqrt(q) dW.
            var_[i] = decay * decay * var_[i] + q_rate_[i] * (-std::expm1(-0.1 * dt_s)) / 0.1;
        }
        last_ts_ns_ = t_ns;
    }

    // Update single asynchronous channel observation; returns standardized innovation z-score.
    double update_channel(const ChannelObs& obs, bool adapt_online_em = true) {
        if (!std::isfinite(obs.value) || !std::isfinite(obs.obs_var) || obs.obs_var <= 0.0) {
            throw std::invalid_argument("Invalid ChannelObs value or variance");
        }
        predict_to(obs.ts_recv_ns);
        const int i = static_cast<int>(obs.channel);
        const double S = var_[i] + obs.obs_var;
        const double innov = obs.value - mean_[i];
        const double z = innov / std::sqrt(std::max(S, 1e-18));
        const double K = var_[i] / S;

        mean_[i] += K * innov;
        var_[i] = std::max(1e-6, (1.0 - K) * var_[i]);
        last_ch_ts_[i] = obs.ts_recv_ns;
        contrib_weight_[i] = K;

        // Lightweight bounded online EM variance adaptation
        if (adapt_online_em) {
            const double target_q = std::clamp(0.05 * (K * innov) * (K * innov), 1e-4, 0.5);
            q_rate_[i] = 0.95 * q_rate_[i] + 0.05 * target_q;
        }
        return z;
    }

    void set_regime_probs(double calm_prob, double stressed_prob) {
        const double s = calm_prob + stressed_prob;
        if (s <= 0.0) throw std::invalid_argument("Regime probabilities must sum > 0");
        regime_prob_ = {calm_prob / s, stressed_prob / s};
    }

    // Check if any channel is stale relative to now_ns.
    bool is_channel_stale(ChannelIdx ch, int64_t now_ns, int64_t max_age_ns) const {
        const int64_t ts = last_ch_ts_[static_cast<int>(ch)];
        return ts == 0 || (now_ns - ts) > max_age_ns;
    }

    double mean(ChannelIdx ch) const { return mean_[static_cast<int>(ch)]; }
    double variance(ChannelIdx ch) const { return var_[static_cast<int>(ch)]; }
    double stddev(ChannelIdx ch) const { return std::sqrt(var_[static_cast<int>(ch)]); }
    double channel_gain(ChannelIdx ch) const { return contrib_weight_[static_cast<int>(ch)]; }

    std::pair<double, double> ci95(ChannelIdx ch) const {
        const double m = mean(ch);
        const double hw = 1.959964 * stddev(ch);
        return {m - hw, m + hw};
    }

    StateEstimate emit(int64_t now_ns, int64_t max_age_ns = 5000000000LL) const {
        StateEstimate st;
        st.ts_asof_ns = now_ns;
        st.instrument_id = instrument_id_;
        st.X_t.assign(mean_.begin(), mean_.end());
        st.R_t = {regime_prob_[0], regime_prob_[1]};
        st.N_t = {0.0};
        st.lambda_t = {mean_[CH_HAWKES_LAMBDA]};
        st.theta_id = theta_id_;
        bool any_stale = false;
        for (int i = 0; i < kStateDim; ++i) {
            if (is_channel_stale(static_cast<ChannelIdx>(i), now_ns, max_age_ns)) {
                any_stale = true;
                break;
            }
        }
        st.stale_flag = any_stale;
        return st;
    }

private:
    std::string instrument_id_;
    std::string theta_id_;
    std::array<double, kStateDim> mean_{};
    std::array<double, kStateDim> prior_mean_{};
    std::array<double, kStateDim> var_{};
    std::array<double, kStateDim> q_rate_{};
    std::array<double, kStateDim> contrib_weight_{};
    std::array<int64_t, kStateDim> last_ch_ts_{};
    std::array<double, 2> regime_prob_{0.8, 0.2};
    int64_t last_ts_ns_{0};
};

}  // namespace aurora::inference
