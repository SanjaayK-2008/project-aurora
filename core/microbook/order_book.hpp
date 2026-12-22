#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../contracts/contracts.hpp"

namespace aurora::microbook {

// Declares what each feed depth permits:
//   L1: top-of-book quote/trade only (no depth >1, no order queue position)
//   L2: aggregated price levels (no order queue position — NEVER fake it)
//   L3: full price-time priority orders (supports exact queue position ahead/behind)
enum class FeedDepth : uint8_t {
    L1 = 1,
    L2 = 2,
    L3 = 3
};

struct MicroFeatures {
    int64_t ts_asof_ns{0};
    int64_t bid_px{0};
    int64_t bid_sz{0};
    int64_t ask_px{0};
    int64_t ask_sz{0};
    int64_t spread_ticks{0};
    double mid_px{0.0};
    double weighted_mid_px{0.0};
    double imbalance{0.0};        // I_t = (q_b - q_a) / (q_b + q_a) in [-1, 1]
    double ofi_delta{0.0};        // Cont-Kukanov-Stoikov (2014) incremental OFI
    double ofi_cum{0.0};          // Cumulative OFI over stream
    double microprice_px{0.0};    // Conditional expectation microprice (Stoikov 2018)
    bool book_valid{false};
    bool queue_pos_enabled{false};
    uint32_t missing_mask{0};
};

struct QueuePosition {
    bool valid{false};
    int64_t qty_ahead{0};
    int64_t qty_behind{0};
    int64_t order_qty{0};
    int64_t price_tick{0};
    Side side{Side::NONE};
};

// Birth-death rates for best bid/ask queues (Cont, Stoikov, Talreja 2010).
// ASSUMPTIONS:
//   - Independent exponential inter-arrivals/cancels/executions (Markovian).
//   - State-dependent rates may depend only on instantaneous queue size q.
// BREAKS WHEN:
//   - Hidden/iceberg liquidity replenishes queue unexpectedly.
//   - Hawkes self-excitation creates clustered memory violating memorylessness.
struct QueueRates {
    double bid_add{1.0};      // lambda_b (arrivals to bid queue)
    double ask_add{1.0};      // lambda_a (arrivals to ask queue)
    double bid_deplete{1.0};  // mu_b + theta_b (market sells + bid cancels)
    double ask_deplete{1.0};  // mu_a + theta_a (market buys + ask cancels)
};

// Exact DP first-passage hitting probability P(ask hits 0 before bid hits 0 | q_b, q_a)
// on a truncated 2D birth-death lattice [0..max_q] x [0..max_q].
// Complexity: O(max_q^2 * iters) via Gauss-Seidel relaxation.
inline double hitting_prob_up(int q_b, int q_a, const QueueRates& r, int max_q = 40, int iters = 400) {
    if (q_a <= 0) return 1.0;
    if (q_b <= 0) return 0.0;
    if (q_b > max_q) q_b = max_q;
    if (q_a > max_q) q_a = max_q;

    const int n = max_q + 1;
    std::vector<double> p(static_cast<size_t>(n * n), 0.5);
    auto idx = [n](int b, int a) { return static_cast<size_t>(b * n + a); };

    // Boundary conditions: ask depleted -> up (1.0); bid depleted -> down (0.0).
    for (int b = 1; b <= max_q; ++b) p[idx(b, 0)] = 1.0;
    for (int a = 1; a <= max_q; ++a) p[idx(0, a)] = 0.0;
    p[idx(0, 0)] = 0.5;

    for (int it = 0; it < iters; ++it) {
        double max_diff = 0.0;
        for (int b = 1; b <= max_q; ++b) {
            for (int a = 1; a <= max_q; ++a) {
                const double wb_add = (b < max_q) ? r.bid_add : 0.0;
                const double wa_add = (a < max_q) ? r.ask_add : 0.0;
                const double wb_dep = r.bid_deplete;
                const double wa_dep = r.ask_deplete;
                const double tot = wb_add + wa_add + wb_dep + wa_dep;
                if (tot <= 0.0) continue;
                const double next_val =
                    (wb_add * p[idx(b + (b < max_q ? 1 : 0), a)] +
                     wa_add * p[idx(b, a + (a < max_q ? 1 : 0))] +
                     wb_dep * p[idx(b - 1, a)] +
                     wa_dep * p[idx(b, a - 1)]) /
                    tot;
                max_diff = std::max(max_diff, std::fabs(next_val - p[idx(b, a)]));
                p[idx(b, a)] = next_val;
            }
        }
        if (max_diff < 1e-9) break;
    }
    return p[idx(q_b, q_a)];
}

// Monte Carlo verifier for the same 2D birth-death first-passage hitting probability.
inline std::pair<double, double> hitting_prob_up_mc(
    int q_b0, int q_a0, const QueueRates& r, int trials = 20000, uint64_t seed = 42, int max_q = 40) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int hits_up = 0;
    for (int t = 0; t < trials; ++t) {
        int b = q_b0;
        int a = q_a0;
        while (b > 0 && a > 0) {
            const double wb_add = (b < max_q) ? r.bid_add : 0.0;
            const double wa_add = (a < max_q) ? r.ask_add : 0.0;
            const double tot = wb_add + wa_add + r.bid_deplete + r.ask_deplete;
            const double draw = u(rng) * tot;
            if (draw < wb_add) {
                ++b;
            } else if (draw < wb_add + wa_add) {
                ++a;
            } else if (draw < wb_add + wa_add + r.bid_deplete) {
                --b;
            } else {
                --a;
            }
        }
        if (a == 0) ++hits_up;
    }
    const double phat = static_cast<double>(hits_up) / static_cast<double>(trials);
    const double se = std::sqrt(phat * (1.0 - phat) / static_cast<double>(trials));
    return {phat, se};
}

// Conditional expectation microprice (Stoikov 2018):
//   microprice = mid + 0.5 * spread * (2 * P_up(I_t, s_t) - 1)
// Reduced form compares directly to:
//   weighted_mid = mid + 0.5 * spread * I_t  (equivalent to linear P_up = 0.5*(1+I_t)).
inline double compute_microprice(double mid_px, double spread_px, double p_up) {
    return mid_px + 0.5 * spread_px * (2.0 * p_up - 1.0);
}

// Execution & Transaction Cost Analysis (TCA) metrics (all in price units or bps).
struct ExecutionMetrics {
    double effective_spread{0.0};        // 2 * side * (exec_px - arrival_mid)
    double realized_spread{0.0};         // 2 * side * (exec_px - markout_mid)
    double markout_return{0.0};          // side * (markout_mid - exec_px)
    double implementation_shortfall{0.0};// side * (exec_px - decision_mid)
};

inline ExecutionMetrics compute_execution_metrics(
    Side side, double exec_px, double arrival_mid, double markout_mid, double decision_mid) {
    const double s = static_cast<double>(static_cast<int>(side));
    ExecutionMetrics m;
    m.effective_spread = 2.0 * s * (exec_px - arrival_mid);
    m.realized_spread = 2.0 * s * (exec_px - markout_mid);
    m.markout_return = s * (markout_mid - exec_px);
    m.implementation_shortfall = s * (exec_px - decision_mid);
    return m;
}

// Proper scoring rules for validation calibration (Brier & log-loss).
inline double brier_score(const std::vector<double>& probs, const std::vector<int>& labels) {
    if (probs.empty() || probs.size() != labels.size()) return std::numeric_limits<double>::quiet_NaN();
    double sum = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const double d = probs[i] - static_cast<double>(labels[i]);
        sum += d * d;
    }
    return sum / static_cast<double>(probs.size());
}

inline double log_loss(const std::vector<double>& probs, const std::vector<int>& labels) {
    if (probs.empty() || probs.size() != labels.size()) return std::numeric_limits<double>::quiet_NaN();
    const double eps = 1e-12;
    double sum = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const double p = std::clamp(probs[i], eps, 1.0 - eps);
        const double y = static_cast<double>(labels[i]);
        sum += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
    }
    return sum / static_cast<double>(probs.size());
}

// One authoritative incremental Limit Order Book (supports L1/L2/L3).
// Snapshot-only / L2 mode strictly disables order-level queue position.
class OrderBook {
public:
    explicit OrderBook(std::string instrument_id, FeedDepth depth = FeedDepth::L3)
        : instrument_id_(std::move(instrument_id)), depth_(depth) {}

    FeedDepth depth() const { return depth_; }
    bool queue_position_enabled() const { return depth_ == FeedDepth::L3 && !snapshot_only_; }

    // Volume conservation counters (L3 mode).
    int64_t total_added() const { return total_added_; }
    int64_t total_canceled() const { return total_canceled_; }
    int64_t total_executed() const { return total_executed_; }
    int64_t total_resting() const { return total_resting_; }
    bool volume_conserved() const {
        return total_added_ == total_canceled_ + total_executed_ + total_resting_;
    }

    // Apply canonical event incrementally. Throws std::runtime_error on unreconcilable negative size.
    MarketSnapshot apply(const Event& ev) {
        const int64_t prev_bid_px = best_bid_px();
        const int64_t prev_bid_sz = best_bid_sz();
        const int64_t prev_ask_px = best_ask_px();
        const int64_t prev_ask_sz = best_ask_sz();
        const bool had_prev_top = (prev_bid_sz > 0 && prev_ask_sz > 0);

        last_ts_ns_ = ev.ts_recv_ns;
        last_data_kind_ = ev.data_kind;

        switch (ev.event_type) {
            case EventType::BOOK_SNAPSHOT: {
                snapshot_only_ = true;
                bids_.clear();
                asks_.clear();
                orders_.clear();
                bid_queues_.clear();
                ask_queues_.clear();
                if (ev.price_tick > 0 && ev.size_lot > 0) bids_[ev.price_tick] = ev.size_lot;
                break;
            }
            case EventType::BOOK_DELTA: {
                snapshot_only_ = true;
                apply_l2_delta(ev.side, ev.price_tick, ev.size_lot);
                break;
            }
            case EventType::BOOK_ADD: {
                if (ev.size_lot < 0) throw std::runtime_error("BOOK_ADD negative size");
                if (depth_ == FeedDepth::L3 && !snapshot_only_ && ev.order_id > 0) {
                    add_l3_order(ev.order_id, ev.side, ev.price_tick, ev.size_lot);
                } else {
                    add_l2_qty(ev.side, ev.price_tick, ev.size_lot);
                }
                break;
            }
            case EventType::BOOK_MODIFY: {
                if (ev.size_lot < 0) throw std::runtime_error("BOOK_MODIFY negative size");
                if (depth_ == FeedDepth::L3 && !snapshot_only_ && ev.order_id > 0) {
                    modify_l3_order(ev.order_id, ev.size_lot);
                }
                break;
            }
            case EventType::BOOK_CANCEL: {
                if (depth_ == FeedDepth::L3 && !snapshot_only_ && ev.order_id > 0) {
                    cancel_l3_order(ev.order_id, ev.size_lot);
                }
                break;
            }
            case EventType::BOOK_EXECUTE: {
                if (ev.size_lot < 0) throw std::runtime_error("BOOK_EXECUTE negative size");
                last_px_ = ev.price_tick;
                last_sz_ = ev.size_lot;
                if (depth_ == FeedDepth::L3 && !snapshot_only_ && ev.order_id > 0) {
                    execute_l3_order(ev.order_id, ev.size_lot);
                }
                break;
            }
            case EventType::TRADE: {
                last_px_ = ev.price_tick;
                last_sz_ = ev.size_lot;
                break;
            }
            case EventType::QUOTE: {
                snapshot_only_ = true;
                bids_.clear();
                asks_.clear();
                if (ev.price_tick > 0 && ev.size_lot > 0) bids_[ev.price_tick] = ev.size_lot;
                break;
            }
            default:
                break;
        }

        // Incremental Cont-Kukanov-Stoikov (2014) OFI update at best bid/ask.
        const int64_t new_bid_px = best_bid_px();
        const int64_t new_bid_sz = best_bid_sz();
        const int64_t new_ask_px = best_ask_px();
        const int64_t new_ask_sz = best_ask_sz();
        double ofi_d = 0.0;
        if (had_prev_top && new_bid_sz > 0 && new_ask_sz > 0) {
            const double d_bid =
                (new_bid_px > prev_bid_px ? static_cast<double>(new_bid_sz)
                 : (new_bid_px == prev_bid_px ? static_cast<double>(new_bid_sz - prev_bid_sz)
                                              : -static_cast<double>(prev_bid_sz)));
            const double d_ask =
                (new_ask_px < prev_ask_px ? static_cast<double>(new_ask_sz)
                 : (new_ask_px == prev_ask_px ? static_cast<double>(new_ask_sz - prev_ask_sz)
                                              : -static_cast<double>(prev_ask_sz)));
            ofi_d = d_bid - d_ask;
            ofi_cum_ += ofi_d;
        }
        last_ofi_delta_ = ofi_d;

        return snapshot();
    }

    // Set best ask level explicitly when ingesting paired snapshot/quote events.
    void set_l2_level(Side side, int64_t price_tick, int64_t size_lot) {
        snapshot_only_ = true;
        apply_l2_delta(side, price_tick, size_lot);
    }

    QueuePosition queue_position(uint64_t order_id) const {
        QueuePosition qp;
        if (!queue_position_enabled()) return qp;  // Disabled honestly for L1/L2/snapshot-only.
        auto it = orders_.find(order_id);
        if (it == orders_.end()) return qp;
        const OrderRef& ref = it->second;
        const auto& qmap = (ref.side == Side::BID) ? bid_queues_ : ask_queues_;
        auto qit = qmap.find(ref.price_tick);
        if (qit == qmap.end()) return qp;

        int64_t ahead = 0;
        int64_t behind = 0;
        bool seen = false;
        for (const auto& entry : qit->second) {
            if (entry.first == order_id) {
                seen = true;
                qp.order_qty = entry.second;
            } else if (!seen) {
                ahead += entry.second;
            } else {
                behind += entry.second;
            }
        }
        if (seen) {
            qp.valid = true;
            qp.qty_ahead = ahead;
            qp.qty_behind = behind;
            qp.price_tick = ref.price_tick;
            qp.side = ref.side;
        }
        return qp;
    }

    MicroFeatures features(double p_up_cond = -1.0) const {
        MicroFeatures f;
        f.ts_asof_ns = last_ts_ns_;
        f.bid_px = best_bid_px();
        f.bid_sz = best_bid_sz();
        f.ask_px = best_ask_px();
        f.ask_sz = best_ask_sz();
        f.ofi_delta = last_ofi_delta_;
        f.ofi_cum = ofi_cum_;
        f.queue_pos_enabled = queue_position_enabled();

        if (f.bid_sz > 0 && f.ask_sz > 0 && f.ask_px > f.bid_px) {
            f.book_valid = true;
            f.spread_ticks = f.ask_px - f.bid_px;
            f.mid_px = 0.5 * static_cast<double>(f.bid_px + f.ask_px);
            const double denom = static_cast<double>(f.bid_sz + f.ask_sz);
            f.imbalance = static_cast<double>(f.bid_sz - f.ask_sz) / denom;
            f.weighted_mid_px =
                (static_cast<double>(f.bid_px) * static_cast<double>(f.ask_sz) +
                 static_cast<double>(f.ask_px) * static_cast<double>(f.bid_sz)) /
                denom;
            const double p_up = (p_up_cond >= 0.0 && p_up_cond <= 1.0)
                                    ? p_up_cond
                                    : 0.5 * (1.0 + f.imbalance);
            f.microprice_px = compute_microprice(f.mid_px, static_cast<double>(f.spread_ticks), p_up);
        } else {
            f.missing_mask = 1u;
        }
        return f;
    }

    MarketSnapshot snapshot() const {
        MarketSnapshot s;
        s.ts_asof_ns = last_ts_ns_;
        s.instrument_id = instrument_id_;
        s.bid_px = best_bid_px();
        s.bid_sz = best_bid_sz();
        s.ask_px = best_ask_px();
        s.ask_sz = best_ask_sz();
        s.last_px = last_px_;
        s.last_sz = last_sz_;
        s.ofi = ofi_cum_;
        s.book_valid = (s.bid_sz > 0 && s.ask_sz > 0 && s.ask_px > s.bid_px);
        s.missing_mask = s.book_valid ? 0u : 1u;
        s.data_kind = last_data_kind_;
        return s;
    }

    int64_t best_bid_px() const { return bids_.empty() ? 0 : bids_.begin()->first; }
    int64_t best_bid_sz() const { return bids_.empty() ? 0 : bids_.begin()->second; }
    int64_t best_ask_px() const { return asks_.empty() ? 0 : asks_.begin()->first; }
    int64_t best_ask_sz() const { return asks_.empty() ? 0 : asks_.begin()->second; }

private:
    struct OrderRef {
        Side side{Side::NONE};
        int64_t price_tick{0};
        int64_t size_lot{0};
    };

    void add_l2_qty(Side side, int64_t price_tick, int64_t qty) {
        if (side == Side::BID) {
            bids_[price_tick] += qty;
        } else if (side == Side::ASK) {
            asks_[price_tick] += qty;
        }
    }

    void apply_l2_delta(Side side, int64_t price_tick, int64_t size_lot) {
        if (size_lot < 0) throw std::runtime_error("BOOK_DELTA negative size");
        if (side == Side::BID) {
            if (size_lot == 0) bids_.erase(price_tick);
            else bids_[price_tick] = size_lot;
        } else if (side == Side::ASK) {
            if (size_lot == 0) asks_.erase(price_tick);
            else asks_[price_tick] = size_lot;
        }
    }

    void add_l3_order(uint64_t order_id, Side side, int64_t price_tick, int64_t qty) {
        if (orders_.count(order_id) > 0) return;
        orders_[order_id] = OrderRef{side, price_tick, qty};
        auto& qmap = (side == Side::BID) ? bid_queues_ : ask_queues_;
        qmap[price_tick].emplace_back(order_id, qty);
        add_l2_qty(side, price_tick, qty);
        total_added_ += qty;
        total_resting_ += qty;
    }

    void modify_l3_order(uint64_t order_id, int64_t new_qty) {
        auto it = orders_.find(order_id);
        if (it == orders_.end()) return;
        const int64_t old_qty = it->second.size_lot;
        const int64_t diff = new_qty - old_qty;
        it->second.size_lot = new_qty;
        auto& qmap = (it->second.side == Side::BID) ? bid_queues_ : ask_queues_;
        for (auto& entry : qmap[it->second.price_tick]) {
            if (entry.first == order_id) {
                entry.second = new_qty;
                break;
            }
        }
        if (it->second.side == Side::BID) bids_[it->second.price_tick] += diff;
        else asks_[it->second.price_tick] += diff;
        if (diff >= 0) total_added_ += diff;
        else total_canceled_ += (-diff);
        total_resting_ += diff;
    }

    void cancel_l3_order(uint64_t order_id, int64_t cancel_qty) {
        auto it = orders_.find(order_id);
        if (it == orders_.end()) return;
        const Side side = it->second.side;
        const int64_t px = it->second.price_tick;
        const int64_t rem = it->second.size_lot;
        const int64_t eff = (cancel_qty <= 0 || cancel_qty >= rem) ? rem : cancel_qty;
        reduce_l3(order_id, side, px, eff, false);
    }

    void execute_l3_order(uint64_t order_id, int64_t exec_qty) {
        auto it = orders_.find(order_id);
        if (it == orders_.end()) return;
        const Side side = it->second.side;
        const int64_t px = it->second.price_tick;
        const int64_t eff = std::min(exec_qty, it->second.size_lot);
        reduce_l3(order_id, side, px, eff, true);
    }

    void reduce_l3(uint64_t order_id, Side side, int64_t px, int64_t eff, bool is_exec) {
        auto& qmap = (side == Side::BID) ? bid_queues_ : ask_queues_;
        auto& dq = qmap[px];
        for (auto dit = dq.begin(); dit != dq.end(); ++dit) {
            if (dit->first == order_id) {
                dit->second -= eff;
                if (dit->second <= 0) dq.erase(dit);
                break;
            }
        }
        if (dq.empty()) qmap.erase(px);

        if (side == Side::BID) {
            bids_[px] -= eff;
            if (bids_[px] <= 0) bids_.erase(px);
        } else {
            asks_[px] -= eff;
            if (asks_[px] <= 0) asks_.erase(px);
        }

        orders_[order_id].size_lot -= eff;
        if (orders_[order_id].size_lot <= 0) orders_.erase(order_id);

        if (is_exec) total_executed_ += eff;
        else total_canceled_ += eff;
        total_resting_ -= eff;
    }

    std::string instrument_id_;
    FeedDepth depth_;
    bool snapshot_only_{false};
    int64_t last_ts_ns_{0};
    int64_t last_px_{0};
    int64_t last_sz_{0};
    double last_ofi_delta_{0.0};
    double ofi_cum_{0.0};
    DataKind last_data_kind_{DataKind::UNKNOWN};

    int64_t total_added_{0};
    int64_t total_canceled_{0};
    int64_t total_executed_{0};
    int64_t total_resting_{0};

    std::map<int64_t, int64_t, std::greater<int64_t>> bids_;
    std::map<int64_t, int64_t, std::less<int64_t>> asks_;
    std::unordered_map<uint64_t, OrderRef> orders_;
    std::unordered_map<int64_t, std::deque<std::pair<uint64_t, int64_t>>> bid_queues_;
    std::unordered_map<int64_t, std::deque<std::pair<uint64_t, int64_t>>> ask_queues_;
};

}  // namespace aurora::microbook
