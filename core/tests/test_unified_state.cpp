#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

#include "../stochsim/unified_state.hpp"

using namespace aurora;
using namespace aurora::inference;

int main() {
    UnifiedStateFilter f("BTCUSDT-SYNTH", "unified_v1");
    std::mt19937_64 rng(2026);
    std::normal_distribution<double> z(0.0, 1.0);

    // 1. Ground-truth 95% credible interval coverage on synthetic stream
    const double true_val = 0.35;
    int covered = 0;
    const int n_obs = 120;
    for (int k = 1; k <= n_obs; ++k) {
        const int64_t ts = static_cast<int64_t>(k) * 1000000000LL;
        f.update_channel({CH_OFI_EMA, ts, true_val + 0.1 * z(rng), 0.01}, false);
        auto [lo, hi] = f.ci95(CH_OFI_EMA);
        if (k >= 10 && true_val >= lo && true_val <= hi) ++covered;
    }
    const double cov = static_cast<double>(covered) / static_cast<double>(n_obs - 9);
    assert(cov >= 0.85 && cov <= 1.0);

    // 2. Safe degradation when channels are missing/stale
    const int64_t t_now = 125LL * 1000000000LL;
    auto st = f.emit(t_now, 10LL * 1000000000LL);
    assert(st.stale_flag == true);  // un-updated option/statarb channels flagged stale honestly
    assert(f.is_channel_stale(CH_ATM_VOL, t_now, 10LL * 1000000000LL));
    assert(!f.is_channel_stale(CH_OFI_EMA, t_now, 10LL * 1000000000LL));
    assert(std::fabs((st.R_t[0] + st.R_t[1]) - 1.0) < 1e-12);

    // 3. Negative tests: backward timestamp & non-positive obs variance throw
    bool threw_ts = false, threw_var = false;
    try { f.predict_to(10LL * 1000000000LL); } catch (const std::invalid_argument&) { threw_ts = true; }
    try { f.update_channel({CH_OFI_EMA, 130LL * 1000000000LL, 0.1, 0.0}); } catch (const std::invalid_argument&) { threw_var = true; }
    assert(threw_ts && threw_var);

    std::cout << "UNIFIED_STATE_PASS cov95=" << cov << " mean_ofi=" << f.mean(CH_OFI_EMA) << "\n";
    return 0;
}
