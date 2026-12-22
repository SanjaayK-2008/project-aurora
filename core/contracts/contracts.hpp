#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace aurora {

enum class DataKind : uint8_t {
    UNKNOWN = 0,
    REAL = 1,
    SYNTHETIC = 2
};

enum class AssetClass : uint8_t {
    SPOT = 0,
    PERP = 1,
    FUTURE = 2,
    OPTION = 3,
    EQUITY = 4,
    ETF = 5,
    INDEX = 6
};

enum class OptionType : uint8_t {
    NONE = 0,
    CALL = 1,
    PUT = 2
};

enum class Side : int8_t {
    NONE = 0,
    BID = 1,
    ASK = -1
};

enum class EventType : uint8_t {
    UNKNOWN = 0,
    BOOK_ADD = 1,
    BOOK_CANCEL = 2,
    BOOK_EXECUTE = 3,
    BOOK_MODIFY = 4,
    BOOK_SNAPSHOT = 5,
    BOOK_DELTA = 6,
    TRADE = 7,
    QUOTE = 8,
    OPTION_QUOTE = 9,
    REF_PRICE = 10
};

enum class RejectReason : uint8_t {
    NONE = 0,
    MALFORMED_ROW = 1,
    MISSING_REQUIRED_FIELD = 2,
    INVALID_DATA_KIND = 3,
    UNKNOWN_INSTRUMENT = 4,
    INVALID_PRICE_TICK = 5,
    INVALID_SIZE_LOT = 6,
    MISSING_SEQUENCE_ID = 7,
    MISSING_ORDER_ID = 8,
    DUPLICATE_SEQ_ID = 9,
    OUT_OF_ORDER_TS = 10,
    SEQ_GAP = 11,
    CROSSED_BOOK = 12,
    CLOCK_SKEW_VIOLATION = 13
};

struct Instrument {
    std::string instrument_id;
    std::string symbol;
    std::string venue;
    AssetClass asset_class{AssetClass::SPOT};
    double tick_size{0.01};
    double lot_size{0.001};
    double multiplier{1.0};
    std::string currency{"USD"};
    std::string calendar{"24x7"};
    int64_t expiry_ns{0};
    double strike{0.0};
    OptionType option_type{OptionType::NONE};
    DataKind data_kind{DataKind::SYNTHETIC};
    std::string source_id;
    std::string license;
};

struct Event {
    uint64_t seq_id{0};
    std::string instrument_id;
    int64_t ts_event_ns{0};
    int64_t ts_recv_ns{0};
    EventType event_type{EventType::UNKNOWN};
    Side side{Side::NONE};
    int64_t price_tick{0};
    int64_t size_lot{0};
    uint64_t order_id{0};
    uint32_t flags{0};
    DataKind data_kind{DataKind::UNKNOWN};
    std::string source_id;

    // Deterministic canonical ordering key: availability time, event time, seq, instrument, order.
    auto order_key() const {
        return std::tie(ts_recv_ns, ts_event_ns, seq_id, instrument_id, order_id);
    }

    bool operator<(const Event& other) const {
        return order_key() < other.order_key();
    }
};

struct MarketSnapshot {
    int64_t ts_asof_ns{0};
    std::string instrument_id;
    int64_t bid_px{0};
    int64_t bid_sz{0};
    int64_t ask_px{0};
    int64_t ask_sz{0};
    int64_t last_px{0};
    int64_t last_sz{0};
    double ofi{0.0};
    bool book_valid{false};
    uint32_t missing_mask{0};
    DataKind data_kind{DataKind::UNKNOWN};
};

struct StateEstimate {
    int64_t ts_asof_ns{0};
    std::string instrument_id;
    std::vector<double> X_t;
    std::vector<double> R_t;
    std::vector<double> N_t;
    std::vector<double> lambda_t;
    std::string theta_id;
    bool stale_flag{false};
};

struct Forecast {
    int64_t ts_asof_ns{0};
    int64_t horizon_ns{0};
    std::string instrument_id;
    char measure{'P'};
    double expected_return{0.0};
    double expected_vol{0.0};
    double intensity_proj{0.0};
    double spread_mean_rev{0.0};
    double interval_lower{0.0};
    double interval_upper{0.0};
    bool valid{false};
    std::string validity_reason;
    std::string theta_id;
};

struct Valuation {
    int64_t ts_asof_ns{0};
    std::string instrument_id;
    char measure{'Q'};
    double forward{0.0};
    double discount_factor{1.0};
    double implied_vol{0.0};
    double fair_price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta_greek{0.0};
    std::string theta_id;
    uint32_t missing_mask{0};
};

struct Decision {
    int64_t ts_asof_ns{0};
    std::string decision_id;
    std::string instrument_id;
    std::string action;
    int64_t target_qty_lot{0};
    int64_t limit_px_tick{0};
    double est_cost_bps{0.0};
    double est_slippage_bps{0.0};
    std::string reason_code;
};

struct RiskReport {
    int64_t ts_asof_ns{0};
    std::string decision_id;
    bool approved{false};
    std::vector<std::string> breach_codes;
    double gross_notional{0.0};
    double net_delta{0.0};
    double net_vega{0.0};
    double drawdown_pct{0.0};
    std::vector<std::string> stale_sources;
};

struct ExperimentManifest {
    std::string run_id;
    std::string git_sha;
    uint64_t seed{0};
    std::string theta_id;
    DataKind data_kind{DataKind::SYNTHETIC};
    std::vector<std::string> source_ids;
    std::string data_hash;
    int64_t train_start_ns{0};
    int64_t train_end_ns{0};
    int64_t val_start_ns{0};
    int64_t val_end_ns{0};
    int64_t test_start_ns{0};
    int64_t test_end_ns{0};
    bool sealed_test{true};
    std::string cost_model_id;
    std::string created_at_utc;
};

// Strict filtration gate: event is admissible at decision time t iff ts_recv_ns <= t.
inline bool is_in_filtration(const Event& ev, int64_t decision_ts_ns) {
    return ev.ts_recv_ns <= decision_ts_ns;
}

}  // namespace aurora
