#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../contracts/contracts.hpp"

namespace aurora {

struct ValidationResult {
    std::vector<Event> accepted;
    std::vector<std::pair<Event, RejectReason>> rejected;
    std::unordered_map<RejectReason, uint64_t> reason_counts;
    uint64_t gap_count{0};
};

// Validate, quarantine invalid records (never silently repair), and deterministically sort.
inline ValidationResult validate_and_sort_events(
    const std::vector<Event>& raw_events,
    const std::unordered_set<std::string>& known_instruments,
    int64_t clock_skew_tol_ns = 0) {
    ValidationResult res;
    std::unordered_map<std::string, uint64_t> last_seq_by_inst;
    std::unordered_map<std::string, int64_t> last_recv_by_inst;
    std::unordered_map<std::string, std::unordered_set<uint64_t>> seen_seq_by_inst;

    auto reject = [&](const Event& ev, RejectReason reason) {
        res.rejected.emplace_back(ev, reason);
        res.reason_counts[reason] += 1;
    };

    for (const auto& ev : raw_events) {
        if (ev.data_kind == DataKind::UNKNOWN) {
            reject(ev, RejectReason::INVALID_DATA_KIND);
            continue;
        }
        if (ev.instrument_id.empty() || ev.source_id.empty() || ev.event_type == EventType::UNKNOWN) {
            reject(ev, RejectReason::MISSING_REQUIRED_FIELD);
            continue;
        }
        if (!known_instruments.empty() && known_instruments.count(ev.instrument_id) == 0) {
            reject(ev, RejectReason::UNKNOWN_INSTRUMENT);
            continue;
        }
        if (ev.seq_id == 0) {
            reject(ev, RejectReason::MISSING_SEQUENCE_ID);
            continue;
        }
        const bool needs_order_id = (ev.event_type == EventType::BOOK_ADD ||
                                     ev.event_type == EventType::BOOK_CANCEL ||
                                     ev.event_type == EventType::BOOK_MODIFY);
        if (needs_order_id && ev.order_id == 0) {
            reject(ev, RejectReason::MISSING_ORDER_ID);
            continue;
        }
        if (ev.price_tick <= 0 && ev.event_type != EventType::BOOK_CANCEL) {
            reject(ev, RejectReason::INVALID_PRICE_TICK);
            continue;
        }
        if (ev.size_lot < 0 || (ev.size_lot == 0 && ev.event_type != EventType::BOOK_CANCEL &&
                                ev.event_type != EventType::REF_PRICE)) {
            reject(ev, RejectReason::INVALID_SIZE_LOT);
            continue;
        }
        if (ev.ts_recv_ns < ev.ts_event_ns - clock_skew_tol_ns) {
            reject(ev, RejectReason::CLOCK_SKEW_VIOLATION);
            continue;
        }
        auto& seen = seen_seq_by_inst[ev.instrument_id];
        if (seen.count(ev.seq_id) > 0) {
            reject(ev, RejectReason::DUPLICATE_SEQ_ID);
            continue;
        }
        auto recv_it = last_recv_by_inst.find(ev.instrument_id);
        if (recv_it != last_recv_by_inst.end() && ev.ts_recv_ns < recv_it->second) {
            reject(ev, RejectReason::OUT_OF_ORDER_TS);
            continue;
        }
        auto seq_it = last_seq_by_inst.find(ev.instrument_id);
        if (seq_it != last_seq_by_inst.end() && ev.seq_id > seq_it->second + 1) {
            res.gap_count += (ev.seq_id - seq_it->second - 1);
            reject(ev, RejectReason::SEQ_GAP);
            continue;
        }

        seen.insert(ev.seq_id);
        last_seq_by_inst[ev.instrument_id] = ev.seq_id;
        last_recv_by_inst[ev.instrument_id] = ev.ts_recv_ns;
        res.accepted.push_back(ev);
    }

    std::sort(res.accepted.begin(), res.accepted.end());
    return res;
}

// Strict F_t filter: returns only events available on or before decision_ts_ns.
inline std::vector<Event> filter_as_of(const std::vector<Event>& sorted_events, int64_t decision_ts_ns) {
    std::vector<Event> out;
    for (const auto& ev : sorted_events) {
        if (is_in_filtration(ev, decision_ts_ns)) {
            out.push_back(ev);
        }
    }
    return out;
}

}  // namespace aurora
