#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "../microbook/order_book.hpp"

using namespace aurora;
using namespace aurora::microbook;

static Event mk(uint64_t seq, int64_t ts, EventType et, Side s, int64_t px, int64_t sz, uint64_t oid) {
    Event e{};
    e.seq_id = seq;
    e.instrument_id = "BTCUSDT-SYNTH";
    e.ts_event_ns = ts;
    e.ts_recv_ns = ts;
    e.event_type = et;
    e.side = s;
    e.price_tick = px;
    e.size_lot = sz;
    e.order_id = oid;
    e.data_kind = DataKind::SYNTHETIC;
    e.source_id = "synth_v1";
    return e;
}

int main() {
    // 1. L3 Price-time priority, volume conservation, queue position, OFI & microprice
    OrderBook book("BTCUSDT-SYNTH", FeedDepth::L3);
    book.apply(mk(1, 100, EventType::BOOK_ADD, Side::BID, 100, 10, 1));
    book.apply(mk(2, 101, EventType::BOOK_ADD, Side::BID, 100, 5, 2));
    book.apply(mk(3, 102, EventType::BOOK_ADD, Side::ASK, 102, 5, 3));

    assert(book.volume_conserved());
    auto qp2 = book.queue_position(2);
    assert(qp2.valid && qp2.qty_ahead == 10 && qp2.qty_behind == 0);

    // Partial execution removes from order 1 (front of queue), shrinking qty_ahead for order 2
    book.apply(mk(4, 103, EventType::BOOK_EXECUTE, Side::BID, 100, 4, 1));
    assert(book.volume_conserved());
    qp2 = book.queue_position(2);
    assert(qp2.valid && qp2.qty_ahead == 6 && qp2.order_qty == 5);

    // Hand-computed features: bid=100 (sz=11), ask=102 (sz=5), spread=2, mid=101
    // I_t = (11-5)/16 = 0.375; weighted_mid = (100*5 + 102*11)/16 = 101.375
    auto feat = book.features();
    assert(feat.book_valid);
    assert(feat.spread_ticks == 2);
    assert(std::fabs(feat.mid_px - 101.0) < 1e-9);
    assert(std::fabs(feat.imbalance - 0.375) < 1e-9);
    assert(std::fabs(feat.weighted_mid_px - 101.375) < 1e-9);
    assert(std::fabs(feat.ofi_delta - (-4.0)) < 1e-9);  // bid dropped by 4, ask unchanged

    // 2. Snapshot-only / L2 MUST disable order-level queue position
    OrderBook l2("BTCUSDT-SYNTH", FeedDepth::L2);
    l2.apply(mk(1, 100, EventType::BOOK_SNAPSHOT, Side::BID, 100, 10, 0));
    l2.set_l2_level(Side::ASK, 101, 10);
    assert(!l2.queue_position_enabled());
    assert(!l2.queue_position(1).valid);

    // 3. Birth-death hitting probability vs exact analytic 2D pure-depletion & Monte Carlo
    // Pure depletion (add=0, equal deplete rates): from (q_b=3, q_a=1), ask hits 0 before bid
    // takes 3 steps iff fewer than 3 bid-depletions occur first -> 1 - (1/2)^3 = 0.875.
    QueueRates sym{0.0, 0.0, 1.0, 1.0};
    double p_dp_sym = hitting_prob_up(3, 1, sym, 20, 1000);
    assert(std::fabs(p_dp_sym - 0.875) < 1e-5);

    QueueRates full{0.8, 0.8, 1.2, 1.2};
    double p_dp = hitting_prob_up(3, 2, full, 20, 1000);
    auto [p_mc, se_mc] = hitting_prob_up_mc(3, 2, full, 30000, 123, 20);
    assert(std::fabs(p_dp - p_mc) < 4.0 * se_mc);

    // 4. Execution & TCA metrics (hand-computed)
    auto tca = compute_execution_metrics(Side::BID, 101.5, 101.0, 102.0, 100.5);
    assert(std::fabs(tca.effective_spread - 1.0) < 1e-9);
    assert(std::fabs(tca.realized_spread - (-1.0)) < 1e-9);
    assert(std::fabs(tca.markout_return - 0.5) < 1e-9);
    assert(std::fabs(tca.implementation_shortfall - 1.0) < 1e-9);

    // 5. Validation calibration: Brier & log-loss (baseline I_t-only vs conditional P_up)
    std::vector<int> y{1, 1, 0, 1, 0, 0};
    std::vector<double> p_base{0.55, 0.55, 0.45, 0.55, 0.45, 0.45};
    std::vector<double> p_cond{0.72, 0.68, 0.30, 0.70, 0.28, 0.32};
    double b_base = brier_score(p_base, y), b_cond = brier_score(p_cond, y);
    double ll_base = log_loss(p_base, y), ll_cond = log_loss(p_cond, y);
    assert(b_cond < b_base && ll_cond < ll_base);

    std::cout << "MICROBOOK_PASS vol_conserved=1 p_dp=" << p_dp
              << " p_mc=" << p_mc << " se=" << se_mc
              << " brier_base=" << b_base << " brier_cond=" << b_cond
              << " ll_base=" << ll_base << " ll_cond=" << ll_cond << "\n";
    return 0;
}
