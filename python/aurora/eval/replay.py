from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from collections import deque
from typing import Sequence

import numpy as np

from aurora.data.harness import SealedTestError, build_manifest
from aurora.data.schemas import CanonicalEvent, DataKind, ExperimentManifest, canonical_event_jsonl


@dataclass(frozen=True)
class ReplayConfig:
    strategy: str = "zero"                 # zero | momentum
    instrument_id: str = "BTCUSDT-SYNTH"
    tick_size: float = 0.01
    lot_size: float = 0.001
    decision_interval_ns: int = 1_000_000_000
    signal_lookback_ns: int = 5_000_000_000
    signal_threshold_bps: float = 5.0
    max_position_lots: float = 10.0
    latency_ns: int = 0
    fee_bps: float = 1.0
    half_spread_bps: float = 2.0
    impact_per_lot: float = 0.0001        # price fraction per lot
    financing_bps_per_year: float = 0.0
    borrow_bps_per_year: float = 0.0      # extra short-borrow, on top of financing
    rebate_bps: float = 0.0
    queue_mode: str = "optimistic"        # optimistic | pessimistic
    cost_multiplier: float = 1.0
    seed: int = 0
    data_kind: str = "SYNTHETIC"
    corporate_actions: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if self.strategy not in {"zero", "momentum"}:
            raise ValueError("strategy must be zero or momentum")
        if self.queue_mode not in {"optimistic", "pessimistic"}:
            raise ValueError("queue_mode must be optimistic or pessimistic")
        if min(self.tick_size, self.lot_size, self.decision_interval_ns, self.signal_lookback_ns, self.max_position_lots) <= 0 or self.latency_ns < 0:
            raise ValueError("invalid replay config")
        if self.fee_bps < 0 or self.half_spread_bps < 0 or self.impact_per_lot < 0 or self.financing_bps_per_year < 0 or self.borrow_bps_per_year < 0 or self.rebate_bps < 0 or self.cost_multiplier < 0:
            raise ValueError("cost parameters must be non-negative")
        for ts, mult in self.corporate_actions:
            if ts <= 0 or mult <= 0.0 or not math.isfinite(mult):
                raise ValueError("corporate actions require a positive timestamp and multiplier")


@dataclass(frozen=True)
class Fill:
    ts_recv_ns: int
    side: int
    qty_lots: float
    price: float
    fee: float
    slippage: float
    impact: float
    queue_mode: str
    ref_price: float = 0.0
    rebate: float = 0.0
    order_id: int = 0
    status: str = "FILLED"


@dataclass(frozen=True)
class ReplayResult:
    manifest_id: str
    config: ReplayConfig
    fills: tuple[Fill, ...]
    final_cash: float
    final_position_lots: float
    final_mark: float
    equity: float
    net_pnl: float
    gross_pnl: float
    total_fees: float
    total_slippage: float
    total_impact: float
    total_financing: float
    total_rebates: float
    total_borrow: float
    cancellations: int
    rejections: int
    max_drawdown_pct: float
    data_kind: str
    accounting_residual: float

    def metrics(self) -> dict[str, float]:
        return {
            "net_pnl": self.net_pnl,
            "gross_pnl": self.gross_pnl,
            "total_fees": self.total_fees,
            "total_slippage": self.total_slippage,
            "total_impact": self.total_impact,
            "total_financing": self.total_financing,
            "total_rebates": self.total_rebates,
            "total_borrow": self.total_borrow,
            "cancellations": float(self.cancellations),
            "rejections": float(self.rejections),
            "max_drawdown_pct": self.max_drawdown_pct,
            "n_fills": float(len(self.fills)),
            "final_position_lots": self.final_position_lots,
            "accounting_residual": self.accounting_residual,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_id": self.manifest_id,
            "config": asdict(self.config),
            "fills": [f.__dict__ for f in self.fills],
            "final_cash": self.final_cash,
            "final_position_lots": self.final_position_lots,
            "final_mark": self.final_mark,
            "equity": self.equity,
            "net_pnl": self.net_pnl,
            "gross_pnl": self.gross_pnl,
            "total_fees": self.total_fees,
            "total_slippage": self.total_slippage,
            "total_impact": self.total_impact,
            "total_financing": self.total_financing,
            "total_rebates": self.total_rebates,
            "total_borrow": self.total_borrow,
            "cancellations": self.cancellations,
            "rejections": self.rejections,
            "max_drawdown_pct": self.max_drawdown_pct,
            "data_kind": self.data_kind,
            "accounting_residual": self.accounting_residual,
        }

    def result_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _price(ev: CanonicalEvent, cfg: ReplayConfig) -> float:
    return float(ev.price_tick) * cfg.tick_size


def _eligible_events(events: Sequence[CanonicalEvent], cfg: ReplayConfig) -> list[CanonicalEvent]:
    out = [e for e in events if e.instrument_id == cfg.instrument_id and e.price_tick > 0 and e.ts_recv_ns > 0]
    out.sort(key=lambda e: e.order_key())
    return out


def simulate_replay(events: Sequence[CanonicalEvent], cfg: ReplayConfig, manifest_id: str = "replay") -> ReplayResult:
    """Deterministic chronological replay. Orders use only ts_recv_ns <= decision time; fills wait latency."""
    evs = _eligible_events(events, cfg)
    if not evs:
        raise ValueError("no eligible events for replay")
    if cfg.strategy == "zero":
        # Still mark the book so accounting/zero-signal controls are exercised.
        pass

    queue_factor = 1.0 if cfg.queue_mode == "optimistic" else 0.5
    cash = 0.0
    position = 0.0
    fees = slippage = impact_cost = financing = rebates = borrow_paid = 0.0
    cancellations = rejections = 0
    next_order_id = 1
    fills: list[Fill] = []
    equity_curve: list[float] = []
    pending_order: dict[str, float | int] | None = None
    last_decision_ts = -1
    price_hist: deque[tuple[int, float]] = deque()
    last_mark = _price(evs[0], cfg)
    actions = tuple(sorted(cfg.corporate_actions, key=lambda item: item[0]))
    action_i = 0

    def mark_equity(mark: float) -> float:
        return cash + position * cfg.lot_size * mark

    for ev in evs:
        ts = ev.ts_recv_ns
        px = _price(ev, cfg)
        if price_hist:
            dt_years = max(0.0, (ts - price_hist[-1][0]) * 1e-9 / (365.0 * 24.0 * 3600.0))
            prev_px = price_hist[-1][1]
            long_notional = max(position, 0.0) * cfg.lot_size * prev_px
            short_notional = max(-position, 0.0) * cfg.lot_size * prev_px
            scale = 1e-4 * dt_years * cfg.cost_multiplier
            fund = long_notional * cfg.financing_bps_per_year * scale
            borrow = short_notional * (cfg.financing_bps_per_year + cfg.borrow_bps_per_year) * scale
            extra_borrow = short_notional * cfg.borrow_bps_per_year * scale
            financing += fund + borrow
            borrow_paid += extra_borrow
            cash -= fund + borrow
        while action_i < len(actions) and actions[action_i][0] <= ts:
            position *= actions[action_i][1]
            action_i += 1
        price_hist.append((ts, px))
        last_mark = px

        target_pos: float | None = None
        if pending_order is not None and ts >= int(pending_order["send_ts"]) + cfg.latency_ns:
            target_pos = float(pending_order["target"])
        trade_lots = 0.0 if target_pos is None else target_pos - position
        if abs(trade_lots) > 1e-12:
            side = 1 if trade_lots > 0 else -1
            desired = abs(trade_lots)
            if abs(position + side * desired) > cfg.max_position_lots + 1e-9:
                rejections += 1
                pending_order = None
            elif ev.size_lot <= 0:
                rejections += 1
            else:
                available = float(ev.size_lot)
                fill_qty = min(desired, available * queue_factor)
                if fill_qty > 1e-12:
                    slip_frac = cfg.half_spread_bps * 1e-4 * cfg.cost_multiplier
                    imp_frac = cfg.impact_per_lot * fill_qty * cfg.cost_multiplier
                    exec_px = px * (1.0 + side * (slip_frac + imp_frac))
                    units = fill_qty * cfg.lot_size
                    fee = exec_px * units * cfg.fee_bps * 1e-4 * cfg.cost_multiplier
                    rebate = exec_px * units * cfg.rebate_bps * 1e-4 * cfg.cost_multiplier
                    cash -= side * exec_px * units + fee - rebate
                    position += side * fill_qty
                    spread_cost = px * slip_frac * units
                    impact = px * imp_frac * units
                    slippage += spread_cost
                    impact_cost += impact
                    fees += fee
                    rebates += rebate
                    status = "PARTIAL" if desired - fill_qty > 1e-12 else "FILLED"
                    fills.append(Fill(
                        ts, side, fill_qty, exec_px, fee, spread_cost, impact, cfg.queue_mode,
                        ref_price=px, rebate=rebate, order_id=int(pending_order["order_id"]) if pending_order else 0,
                        status=status,
                    ))
                    # Absolute target is unchanged by a partial fill. Latency is not restarted.
                    if abs(target_pos - position) <= 1e-12:
                        pending_order = None
                else:
                    rejections += 1

        if last_decision_ts < 0 or ts - last_decision_ts >= cfg.decision_interval_ns:
            last_decision_ts = ts
            if cfg.strategy == "momentum":
                cutoff = ts - cfg.signal_lookback_ns
                ref_px = None
                while price_hist and price_hist[0][0] <= cutoff:
                    ref_px = price_hist[0][1]
                    price_hist.popleft()
                if ref_px is None and price_hist:
                    ref_px = price_hist[0][1]
                if ref_px is not None and px > 0:
                    ret_bps = (px - ref_px) / ref_px * 1e4
                    if abs(ret_bps) >= cfg.signal_threshold_bps:
                        target = math.copysign(cfg.max_position_lots, ret_bps)
                    else:
                        target = 0.0
                else:
                    target = 0.0
            else:
                target = 0.0
            target = float(np.clip(target, -cfg.max_position_lots, cfg.max_position_lots))
            if pending_order is None or float(pending_order["target"]) != target:
                if pending_order is not None:
                    cancellations += 1
                if abs(target - position) <= 1e-12:
                    pending_order = None
                else:
                    pending_order = {"target": target, "send_ts": ts, "order_id": next_order_id}
                    next_order_id += 1
        equity_curve.append(mark_equity(px))

    final_mark = last_mark
    equity = mark_equity(final_mark)
    gross_pnl = equity + fees + slippage + impact_cost + financing - rebates
    net_pnl = equity
    peak = equity_curve[0] if equity_curve else equity
    max_dd = 0.0
    for e in equity_curve:
        peak = max(peak, e)
        if peak > 1e-12:
            max_dd = max(max_dd, (peak - e) / peak * 100.0)
    exec_cash = 0.0
    embedded = 0.0
    for fill in fills:
        units = fill.qty_lots * cfg.lot_size
        exec_cash += fill.side * fill.price * units
        embedded += fill.side * (fill.price - fill.ref_price) * units
    cash_gap = abs(cash - (-exec_cash - fees + rebates - financing))
    mtm_gap = abs(equity - (cash + position * cfg.lot_size * final_mark))
    cost_gap = abs(embedded - (slippage + impact_cost))
    residual = cash_gap + mtm_gap + cost_gap
    return ReplayResult(
        manifest_id=manifest_id, config=cfg, fills=tuple(fills), final_cash=cash,
        final_position_lots=position, final_mark=final_mark, equity=equity, net_pnl=net_pnl,
        gross_pnl=gross_pnl, total_fees=fees, total_slippage=slippage, total_impact=impact_cost,
        total_financing=financing, total_rebates=rebates, total_borrow=borrow_paid,
        cancellations=cancellations, rejections=rejections, max_drawdown_pct=max_dd,
        data_kind=cfg.data_kind, accounting_residual=residual,
    )


def run_replay_suite(
    events: Sequence[CanonicalEvent],
    base_cfg: ReplayConfig,
    run_id: str = "replay_suite",
    seed: int = 0,
    allow_sealed_test: bool = False,
    final_evaluation: bool = False,
) -> tuple[dict[str, ReplayResult], ExperimentManifest]:
    """Run zero/momentum x optimistic/pessimistic x cost-stress ablations and return manifest."""
    if allow_sealed_test and not final_evaluation:
        raise SealedTestError("sealed test requires final_evaluation=True")
    ts = [e.ts_recv_ns for e in events if e.ts_recv_ns > 0]
    if not ts:
        raise ValueError("no timestamps for manifest")
    data_hash = hashlib.sha256("".join(canonical_event_jsonl(e) for e in sorted(events, key=lambda x: x.order_key())).encode()).hexdigest()
    results: dict[str, ReplayResult] = {}
    for strategy in ("zero", "momentum"):
        for queue in ("optimistic", "pessimistic"):
            for mult in (1.0, 2.0):
                cfg = ReplayConfig(**{**base_cfg.__dict__, "strategy": strategy, "queue_mode": queue, "cost_multiplier": mult, "seed": seed})
                key = f"{strategy}_{queue}_cost{mult:g}"
                results[key] = simulate_replay(events, cfg, manifest_id=f"{run_id}_{key}")
    flat_metrics: dict[str, float] = {}
    for key, res in results.items():
        for mk, mv in res.metrics().items():
            flat_metrics[f"{key}.{mk}"] = mv
    manifest = build_manifest(
        run_id=run_id, seed=seed, theta_id="replay_v1", data_kind=DataKind(base_cfg.data_kind),
        source_ids=sorted({e.source_id for e in events}), data_hash=data_hash,
        bounds=_suite_bounds(ts), sealed_test=allow_sealed_test,
        cost_model_id=f"replay_{base_cfg.fee_bps}_{base_cfg.half_spread_bps}",
        config={**asdict(base_cfg), "seed": seed},
        metrics_summary=flat_metrics,
    )
    return results, manifest


def _suite_bounds(ts: Sequence[int]):
    from aurora.data.harness import SplitBoundaries
    lo, hi = min(ts), max(ts)
    span = max(1, hi - lo)
    return SplitBoundaries(lo, lo + int(span * 0.6), lo + int(span * 0.65), lo + int(span * 0.85), lo + int(span * 0.9), hi, 0, 0)
