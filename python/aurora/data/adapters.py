"""Streaming adapters, validation with quarantine (never silent repair), and hash-keyed cache."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from .schemas import (
    AssetClass,
    CanonicalEvent,
    DataKind,
    EventType,
    Instrument,
    OptionType,
    QuarantineRecord,
    RejectReason,
    Side,
    canonical_event_jsonl,
)

ORDER_ID_REQUIRED_TYPES = {EventType.BOOK_ADD, EventType.BOOK_CANCEL, EventType.BOOK_MODIFY}
QUOTE_TYPES = {EventType.QUOTE, EventType.OPTION_QUOTE, EventType.BOOK_SNAPSHOT}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_jsonl(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (1-based line_no, raw_line) without loading full file into RAM."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if stripped:
                yield line_no, stripped


def load_instruments_jsonl(path: Path) -> dict[str, Instrument]:
    instruments: dict[str, Instrument] = {}
    for _, line in stream_jsonl(path):
        row = json.loads(line)
        inst = Instrument(
            instrument_id=row["instrument_id"],
            symbol=row["symbol"],
            venue=row["venue"],
            asset_class=AssetClass(row["asset_class"]),
            tick_size=float(row["tick_size"]),
            lot_size=float(row["lot_size"]),
            multiplier=float(row.get("multiplier", 1.0)),
            currency=row["currency"],
            calendar=row.get("calendar", "24x7"),
            expiry_ns=int(row.get("expiry_ns", 0)),
            strike=float(row.get("strike", 0.0)),
            option_type=OptionType(row.get("option_type", "NONE")),
            data_kind=DataKind(row["data_kind"]),
            source_id=row["source_id"],
            license=row["license"],
            adjustment_policy=row.get("adjustment_policy", "NONE"),
        )
        instruments[inst.instrument_id] = inst
    return instruments


def _parse_side(raw: Any) -> Side:
    if raw in (1, "1", "B", "BID", "BUY"):
        return Side.BID
    if raw in (-1, "-1", "A", "S", "ASK", "SELL"):
        return Side.ASK
    return Side.NONE


def adapt_raw_row(
    row: dict[str, Any],
    instruments: dict[str, Instrument],
    ingest_batch_id: str,
) -> tuple[CanonicalEvent | None, RejectReason, str]:
    """Adapt a single raw dict to CanonicalEvent or return an explicit RejectReason."""
    required = ("instrument_id", "ts_event_ns", "ts_recv_ns", "event_type", "data_kind", "source_id")
    for k in required:
        if k not in row or row[k] is None or row[k] == "":
            return None, RejectReason.MISSING_REQUIRED_FIELD, f"missing field '{k}'"

    try:
        data_kind = DataKind(str(row["data_kind"]).upper())
    except ValueError:
        return None, RejectReason.INVALID_DATA_KIND, f"invalid data_kind={row['data_kind']}"
    if data_kind == DataKind.UNKNOWN:
        return None, RejectReason.INVALID_DATA_KIND, "data_kind cannot be UNKNOWN"

    inst_id = str(row["instrument_id"])
    if inst_id not in instruments:
        return None, RejectReason.UNKNOWN_INSTRUMENT, f"unknown instrument_id={inst_id}"
    inst = instruments[inst_id]

    try:
        ev_type = EventType(str(row["event_type"]).upper())
    except ValueError:
        return None, RejectReason.MALFORMED_ROW, f"invalid event_type={row['event_type']}"

    try:
        seq_id = int(row.get("seq_id", 0))
        ts_event_ns = int(row["ts_event_ns"])
        ts_recv_ns = int(row["ts_recv_ns"])
        order_id = int(row.get("order_id", 0))
        flags = int(row.get("flags", 0))
        price_tick = int(row["price_tick"]) if "price_tick" in row else inst.price_to_tick(float(row["price"]))
        size_lot = int(row["size_lot"]) if "size_lot" in row else inst.size_to_lot(float(row.get("size", 0.0)))
        ask_px_tick = (
            int(row["ask_price_tick"])
            if "ask_price_tick" in row
            else (inst.price_to_tick(float(row["ask_price"])) if "ask_price" in row else 0)
        )
        ask_sz_lot = (
            int(row["ask_size_lot"])
            if "ask_size_lot" in row
            else (inst.size_to_lot(float(row["ask_size"])) if "ask_size" in row else 0)
        )
        underlying_px_tick = (
            int(row["underlying_price_tick"])
            if "underlying_price_tick" in row
            else (inst.price_to_tick(float(row["underlying_price"])) if "underlying_price" in row else 0)
        )
        implied_vol = float(row.get("implied_vol", 0.0))
        delta = float(row.get("delta", 0.0))
    except (KeyError, TypeError, ValueError) as exc:
        return None, RejectReason.MALFORMED_ROW, f"parse error: {exc}"

    if seq_id <= 0:
        return None, RejectReason.MISSING_SEQUENCE_ID, "seq_id must be > 0"
    if ev_type in ORDER_ID_REQUIRED_TYPES and order_id <= 0:
        return None, RejectReason.MISSING_ORDER_ID, f"{ev_type.value} requires order_id > 0"
    if price_tick <= 0 and ev_type != EventType.BOOK_CANCEL:
        return None, RejectReason.INVALID_PRICE_TICK, f"price_tick={price_tick} must be > 0"
    if size_lot < 0 or (size_lot == 0 and ev_type not in (EventType.BOOK_CANCEL, EventType.REF_PRICE)):
        return None, RejectReason.INVALID_SIZE_LOT, f"size_lot={size_lot} invalid for {ev_type.value}"
    if ev_type in QUOTE_TYPES and ask_px_tick > 0 and price_tick >= ask_px_tick:
        return None, RejectReason.CROSSED_BOOK, f"crossed book bid_tick={price_tick} >= ask_tick={ask_px_tick}"

    ev = CanonicalEvent(
        seq_id=seq_id,
        instrument_id=inst_id,
        ts_event_ns=ts_event_ns,
        ts_recv_ns=ts_recv_ns,
        event_type=ev_type,
        side=_parse_side(row.get("side", 0)),
        price_tick=price_tick,
        size_lot=size_lot,
        order_id=order_id,
        flags=flags,
        data_kind=data_kind,
        source_id=str(row["source_id"]),
        license=str(row.get("license", inst.license)),
        schema_version="1.0",
        ingest_batch_id=ingest_batch_id,
        ask_price_tick=ask_px_tick,
        ask_size_lot=ask_sz_lot,
        underlying_price_tick=underlying_px_tick,
        implied_vol=implied_vol,
        delta=delta,
    )
    return ev, RejectReason.NONE, ""


@dataclass
class NormalizationResult:
    input_hash: str
    events: list[CanonicalEvent]
    quarantine: list[QuarantineRecord]
    reason_counts: dict[str, int]
    gap_count: int
    cache_hit: bool = False
    canonical_path: Path | None = None
    quarantine_path: Path | None = None


def normalize_stream_to_events(
    raw_path: Path,
    instruments: dict[str, Instrument],
    cache_dir: Path | None = None,
    clock_skew_tol_ns: int = 0,
    ingest_batch_id: str | None = None,
) -> NormalizationResult:
    """Normalize raw JSONL stream -> deterministic canonical JSONL + quarantine log.

    Rejects are quarantined with reason codes (never silently repaired).
    Results are cached under `cache_dir` keyed by SHA-256 of the raw input file.
    """
    input_hash = sha256_file(raw_path)
    batch_id = ingest_batch_id or input_hash[:12]

    canonical_path: Path | None = None
    quarantine_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        canonical_path = cache_dir / f"{input_hash}.events.jsonl"
        quarantine_path = cache_dir / f"{input_hash}.quarantine.jsonl"
        summary_path = cache_dir / f"{input_hash}.summary.json"
        if canonical_path.exists() and quarantine_path.exists() and summary_path.exists():
            events: list[CanonicalEvent] = []
            for _, line in stream_jsonl(canonical_path):
                r = json.loads(line)
                events.append(
                    CanonicalEvent(
                        seq_id=r["seq_id"],
                        instrument_id=r["instrument_id"],
                        ts_event_ns=r["ts_event_ns"],
                        ts_recv_ns=r["ts_recv_ns"],
                        event_type=EventType(r["event_type"]),
                        side=Side(r["side"]),
                        price_tick=r["price_tick"],
                        size_lot=r["size_lot"],
                        order_id=r["order_id"],
                        flags=r["flags"],
                        data_kind=DataKind(r["data_kind"]),
                        source_id=r["source_id"],
                        license=r["license"],
                        schema_version=r["schema_version"],
                        ingest_batch_id=r["ingest_batch_id"],
                        ask_price_tick=r["ask_price_tick"],
                        ask_size_lot=r["ask_size_lot"],
                        underlying_price_tick=r["underlying_price_tick"],
                        implied_vol=r["implied_vol"],
                        delta=r["delta"],
                    )
                )
            quarantine: list[QuarantineRecord] = []
            for _, line in stream_jsonl(quarantine_path):
                q = json.loads(line)
                quarantine.append(
                    QuarantineRecord(
                        line_no=q["line_no"],
                        reason=RejectReason(q["reason"]),
                        detail=q["detail"],
                        raw_payload=q["raw_payload"],
                    )
                )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            return NormalizationResult(
                input_hash=input_hash,
                events=events,
                quarantine=quarantine,
                reason_counts=summary["reason_counts"],
                gap_count=summary["gap_count"],
                cache_hit=True,
                canonical_path=canonical_path,
                quarantine_path=quarantine_path,
            )

    accepted: list[CanonicalEvent] = []
    quarantine_out: list[QuarantineRecord] = []
    counts: Counter[str] = Counter()
    seen_seq: dict[str, set[int]] = {}
    last_seq: dict[str, int] = {}
    last_recv: dict[str, int] = {}
    gap_count = 0

    for line_no, raw_line in stream_jsonl(raw_path):
        try:
            row = json.loads(raw_line)
            if not isinstance(row, dict):
                raise ValueError("row must be JSON object")
        except ValueError as exc:
            counts[RejectReason.MALFORMED_ROW.value] += 1
            quarantine_out.append(QuarantineRecord(line_no, RejectReason.MALFORMED_ROW, str(exc), raw_line))
            continue

        ev, reason, detail = adapt_raw_row(row, instruments, ingest_batch_id=batch_id)
        if ev is None:
            counts[reason.value] += 1
            quarantine_out.append(QuarantineRecord(line_no, reason, detail, raw_line))
            continue

        if ev.ts_recv_ns < ev.ts_event_ns - clock_skew_tol_ns:
            counts[RejectReason.CLOCK_SKEW_VIOLATION.value] += 1
            quarantine_out.append(
                QuarantineRecord(
                    line_no,
                    RejectReason.CLOCK_SKEW_VIOLATION,
                    f"ts_recv_ns={ev.ts_recv_ns} < ts_event_ns={ev.ts_event_ns}",
                    raw_line,
                )
            )
            continue

        inst_seen = seen_seq.setdefault(ev.instrument_id, set())
        if ev.seq_id in inst_seen:
            counts[RejectReason.DUPLICATE_SEQ_ID.value] += 1
            quarantine_out.append(
                QuarantineRecord(line_no, RejectReason.DUPLICATE_SEQ_ID, f"dup seq_id={ev.seq_id}", raw_line)
            )
            continue

        if ev.instrument_id in last_recv and ev.ts_recv_ns < last_recv[ev.instrument_id]:
            counts[RejectReason.OUT_OF_ORDER_TS.value] += 1
            quarantine_out.append(
                QuarantineRecord(
                    line_no,
                    RejectReason.OUT_OF_ORDER_TS,
                    f"ts_recv_ns={ev.ts_recv_ns} < prev={last_recv[ev.instrument_id]}",
                    raw_line,
                )
            )
            continue

        if ev.instrument_id in last_seq and ev.seq_id > last_seq[ev.instrument_id] + 1:
            missing = ev.seq_id - last_seq[ev.instrument_id] - 1
            gap_count += missing
            counts[RejectReason.SEQ_GAP.value] += 1
            quarantine_out.append(
                QuarantineRecord(
                    line_no,
                    RejectReason.SEQ_GAP,
                    f"seq gap {last_seq[ev.instrument_id]} -> {ev.seq_id} (missing {missing})",
                    raw_line,
                )
            )
            continue

        inst_seen.add(ev.seq_id)
        last_seq[ev.instrument_id] = ev.seq_id
        last_recv[ev.instrument_id] = ev.ts_recv_ns
        accepted.append(ev)

    # Deterministic canonical sort
    accepted.sort(key=lambda e: e.order_key())

    if cache_dir is not None and canonical_path is not None and quarantine_path is not None:
        canonical_bytes = "\n".join(canonical_event_jsonl(e) for e in accepted) + ("\n" if accepted else "")
        canonical_path.write_text(canonical_bytes, encoding="utf-8", newline="\n")
        q_bytes = "\n".join(
            json.dumps(q.to_dict(), sort_keys=True, separators=(",", ":")) for q in quarantine_out
        ) + ("\n" if quarantine_out else "")
        quarantine_path.write_text(q_bytes, encoding="utf-8", newline="\n")
        summary_path.write_text(
            json.dumps({"reason_counts": dict(counts), "gap_count": gap_count}, sort_keys=True),
            encoding="utf-8",
            newline="\n",
        )

    return NormalizationResult(
        input_hash=input_hash,
        events=accepted,
        quarantine=quarantine_out,
        reason_counts=dict(counts),
        gap_count=gap_count,
        cache_hit=False,
        canonical_path=canonical_path,
        quarantine_path=quarantine_path,
    )
