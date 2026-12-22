#include <cassert>
#include <iostream>
#include <unordered_set>
#include <vector>

#include "../contracts/contracts.hpp"
#include "../engine/event_stream.hpp"

int main() {
    using namespace aurora;
    std::unordered_set<std::string> insts{"BTCUSDT-SYNTH"};

    Event e1{};
    e1.seq_id = 1; e1.instrument_id = "BTCUSDT-SYNTH";
    e1.ts_event_ns = 1000; e1.ts_recv_ns = 1010;
    e1.event_type = EventType::BOOK_ADD; e1.side = Side::BID;
    e1.price_tick = 10000; e1.size_lot = 5; e1.order_id = 101;
    e1.data_kind = DataKind::SYNTHETIC; e1.source_id = "synth_v1";

    Event dup = e1;  // duplicate seq_id
    Event gap = e1; gap.seq_id = 3; gap.ts_event_ns = 1020; gap.ts_recv_ns = 1030; gap.order_id = 103;
    Event ooo = e1; ooo.seq_id = 2; ooo.ts_event_ns = 900; ooo.ts_recv_ns = 950; ooo.order_id = 102;
    Event future = e1; future.seq_id = 2; future.ts_event_ns = 2000; future.ts_recv_ns = 2050; future.order_id = 104;
    Event bad_oid = e1; bad_oid.seq_id = 2; bad_oid.order_id = 0; bad_oid.ts_recv_ns = 1020;

    auto res = validate_and_sort_events({e1, dup, ooo, gap, bad_oid, future}, insts);
    assert(res.accepted.size() == 2);
    assert(res.reason_counts[RejectReason::DUPLICATE_SEQ_ID] == 1);
    assert(res.reason_counts[RejectReason::OUT_OF_ORDER_TS] == 1);
    assert(res.reason_counts[RejectReason::SEQ_GAP] == 1);
    assert(res.reason_counts[RejectReason::MISSING_ORDER_ID] == 1);
    assert(res.gap_count == 1);

    auto asof = filter_as_of(res.accepted, 1500);
    assert(asof.size() == 1);
    assert(asof[0].seq_id == 1);

    std::cout << "CPP_CORE_PASS accepted=" << res.accepted.size()
              << " rejected=" << res.rejected.size()
              << " gaps=" << res.gap_count << "\n";
    return 0;
}
