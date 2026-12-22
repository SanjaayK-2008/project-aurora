"""Canonical contracts mirroring core/contracts/contracts.hpp (1:1 field names & semantics)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from typing import Any


class DataKind(str, Enum):
    UNKNOWN = "UNKNOWN"
    REAL = "REAL"
    SYNTHETIC = "SYNTHETIC"


class AssetClass(str, Enum):
    SPOT = "SPOT"
    PERP = "PERP"
    FUTURE = "FUTURE"
    OPTION = "OPTION"
    EQUITY = "EQUITY"
    ETF = "ETF"
    INDEX = "INDEX"


class OptionType(str, Enum):
    NONE = "NONE"
    CALL = "CALL"
    PUT = "PUT"


class Side(int, Enum):
    NONE = 0
    BID = 1
    ASK = -1


class EventType(str, Enum):
    UNKNOWN = "UNKNOWN"
    BOOK_ADD = "BOOK_ADD"
    BOOK_CANCEL = "BOOK_CANCEL"
    BOOK_EXECUTE = "BOOK_EXECUTE"
    BOOK_MODIFY = "BOOK_MODIFY"
    BOOK_SNAPSHOT = "BOOK_SNAPSHOT"
    BOOK_DELTA = "BOOK_DELTA"
    TRADE = "TRADE"
    QUOTE = "QUOTE"
    OPTION_QUOTE = "OPTION_QUOTE"
    REF_PRICE = "REF_PRICE"


class RejectReason(str, Enum):
    NONE = "NONE"
    MALFORMED_ROW = "MALFORMED_ROW"
    MISSING_REQUIRED_FIELD = "MISSING_REQUIRED_FIELD"
    INVALID_DATA_KIND = "INVALID_DATA_KIND"
    UNKNOWN_INSTRUMENT = "UNKNOWN_INSTRUMENT"
    INVALID_PRICE_TICK = "INVALID_PRICE_TICK"
    INVALID_SIZE_LOT = "INVALID_SIZE_LOT"
    MISSING_SEQUENCE_ID = "MISSING_SEQUENCE_ID"
    MISSING_ORDER_ID = "MISSING_ORDER_ID"
    DUPLICATE_SEQ_ID = "DUPLICATE_SEQ_ID"
    OUT_OF_ORDER_TS = "OUT_OF_ORDER_TS"
    SEQ_GAP = "SEQ_GAP"
    CROSSED_BOOK = "CROSSED_BOOK"
    CLOCK_SKEW_VIOLATION = "CLOCK_SKEW_VIOLATION"


@dataclass(frozen=True)
class Instrument:
    instrument_id: str
    symbol: str
    venue: str
    asset_class: AssetClass
    tick_size: float
    lot_size: float
    multiplier: float
    currency: str
    calendar: str
    expiry_ns: int
    strike: float
    option_type: OptionType
    data_kind: DataKind
    source_id: str
    license: str
    adjustment_policy: str = "NONE"  # e.g., NONE (crypto 24x7), SPLIT_ONLY, TOTAL_RETURN

    def price_to_tick(self, price: float) -> int:
        return int(round(price / self.tick_size))

    def size_to_lot(self, size: float) -> int:
        return int(round(size / self.lot_size))


@dataclass(frozen=True)
class CorporateAction:
    instrument_id: str
    effective_ts_ns: int
    action_type: str  # SPLIT | DIVIDEND | CONTRACT_CHANGE
    factor: float
    cash_amount: float
    currency: str
    source_id: str
    data_kind: DataKind


@dataclass(frozen=True)
class CanonicalEvent:
    seq_id: int
    instrument_id: str
    ts_event_ns: int
    ts_recv_ns: int
    event_type: EventType
    side: Side
    price_tick: int
    size_lot: int
    order_id: int
    flags: int
    data_kind: DataKind
    source_id: str
    license: str
    schema_version: str = "1.0"
    ingest_batch_id: str = "default"
    # Optional auxiliary fields stored cleanly for QUOTE / OPTION_QUOTE / REF_PRICE / SNAPSHOT
    ask_price_tick: int = 0
    ask_size_lot: int = 0
    underlying_price_tick: int = 0
    implied_vol: float = 0.0
    delta: float = 0.0

    def order_key(self) -> tuple[int, int, int, str, int]:
        """Deterministic canonical ordering key: (ts_recv_ns, ts_event_ns, seq_id, instrument_id, order_id)."""
        return (self.ts_recv_ns, self.ts_event_ns, self.seq_id, self.instrument_id, self.order_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "instrument_id": self.instrument_id,
            "ts_event_ns": self.ts_event_ns,
            "ts_recv_ns": self.ts_recv_ns,
            "event_type": self.event_type.value,
            "side": int(self.side.value),
            "price_tick": self.price_tick,
            "size_lot": self.size_lot,
            "order_id": self.order_id,
            "flags": self.flags,
            "data_kind": self.data_kind.value,
            "source_id": self.source_id,
            "license": self.license,
            "schema_version": self.schema_version,
            "ingest_batch_id": self.ingest_batch_id,
            "ask_price_tick": self.ask_price_tick,
            "ask_size_lot": self.ask_size_lot,
            "underlying_price_tick": self.underlying_price_tick,
            "implied_vol": self.implied_vol,
            "delta": self.delta,
        }


@dataclass(frozen=True)
class QuarantineRecord:
    line_no: int
    reason: RejectReason
    detail: str
    raw_payload: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_no": self.line_no,
            "reason": self.reason.value,
            "detail": self.detail,
            "raw_payload": self.raw_payload,
        }


@dataclass(frozen=True)
class Forecast:
    ts_asof_ns: int
    horizon_ns: int
    instrument_id: str
    measure: str
    expected_return: float
    expected_vol: float
    intensity_proj: float
    spread_mean_rev: float
    interval_lower: float
    interval_upper: float
    valid: bool
    validity_reason: str
    theta_id: str
    data_kind: DataKind


@dataclass(frozen=True)
class ExperimentManifest:
    run_id: str
    code_version: str
    seed: int
    theta_id: str
    data_kind: DataKind
    source_ids: list[str]
    data_hash: str
    split_boundaries: dict[str, int]
    sealed_test: bool
    cost_model_id: str
    config: dict[str, Any] = field(default_factory=dict)
    metrics_summary: dict[str, float] = field(default_factory=dict)
    created_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["data_kind"] = self.data_kind.value
        return out


def canonical_event_jsonl(event: CanonicalEvent) -> str:
    """Deterministic compact JSON line representation (byte-identical across runs)."""
    return json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":"))
