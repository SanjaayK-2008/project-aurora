"""Leakage-safe as-of join, chronological purge/embargo splits, sealed test guard, ExperimentManifest."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Sequence

from .schemas import CanonicalEvent, DataKind, ExperimentManifest


class SealedTestError(RuntimeError):
    """Raised when code attempts to access the sealed test period without explicit authorization."""


@dataclass(frozen=True)
class SplitBoundaries:
    train_start_ns: int
    train_end_ns: int
    val_start_ns: int
    val_end_ns: int
    test_start_ns: int
    test_end_ns: int
    purge_ns: int
    embargo_ns: int

    def to_dict(self) -> dict[str, int]:
        return {
            "train_start_ns": self.train_start_ns,
            "train_end_ns": self.train_end_ns,
            "val_start_ns": self.val_start_ns,
            "val_end_ns": self.val_end_ns,
            "test_start_ns": self.test_start_ns,
            "test_end_ns": self.test_end_ns,
            "purge_ns": self.purge_ns,
            "embargo_ns": self.embargo_ns,
        }


def as_of_join(
    decision_times_ns: Sequence[int],
    events: Sequence[CanonicalEvent],
    instrument_id: str | None = None,
) -> list[CanonicalEvent | None]:
    """Return for each decision time t the latest event with ts_recv_ns <= t.

    Strictly forbids look-ahead: raises AssertionError if any returned event has ts_recv_ns > t.
    """
    filtered = [e for e in events if instrument_id is None or e.instrument_id == instrument_id]
    filtered.sort(key=lambda e: e.order_key())

    out: list[CanonicalEvent | None] = []
    idx = 0
    latest: CanonicalEvent | None = None
    for t in sorted(decision_times_ns):
        while idx < len(filtered) and filtered[idx].ts_recv_ns <= t:
            latest = filtered[idx]
            idx += 1
        if latest is not None and latest.ts_recv_ns > t:
            raise AssertionError(f"Future leakage detected: ts_recv_ns={latest.ts_recv_ns} > t={t}")
        out.append(latest)
    return out


def make_chronological_splits(
    start_ns: int,
    end_ns: int,
    label_horizon_ns: int,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    embargo_ns: int | None = None,
) -> SplitBoundaries:
    """Compute chronological train / val / test splits with purge & embargo matched to label horizon."""
    if end_ns <= start_ns:
        raise ValueError("end_ns must be > start_ns")
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("invalid train/val fractions")

    purge = max(0, int(label_horizon_ns))
    embargo = purge if embargo_ns is None else max(0, int(embargo_ns))
    span = end_ns - start_ns

    raw_train_end = start_ns + int(span * train_frac)
    raw_val_end = start_ns + int(span * (train_frac + val_frac))

    train_end = raw_train_end - purge
    val_start = raw_train_end + embargo
    val_end = raw_val_end - purge
    test_start = raw_val_end + embargo

    if not (start_ns < train_end < val_start < val_end < test_start < end_ns):
        raise ValueError("time span too short for requested purge/embargo windows")

    return SplitBoundaries(
        train_start_ns=start_ns,
        train_end_ns=train_end,
        val_start_ns=val_start,
        val_end_ns=val_end,
        test_start_ns=test_start,
        test_end_ns=end_ns,
        purge_ns=purge,
        embargo_ns=embargo,
    )


def slice_split(
    events: Sequence[CanonicalEvent],
    bounds: SplitBoundaries,
    split: str,
    allow_sealed_test: bool = False,
) -> list[CanonicalEvent]:
    """Slice canonical events strictly by ts_recv_ns into train / val / test.

    The test split is sealed by default and raises SealedTestError unless allow_sealed_test=True.
    """
    if split == "train":
        lo, hi = bounds.train_start_ns, bounds.train_end_ns
    elif split == "val":
        lo, hi = bounds.val_start_ns, bounds.val_end_ns
    elif split == "test":
        if not allow_sealed_test:
            raise SealedTestError("Test period is sealed. Set allow_sealed_test=True only for final evaluation.")
        lo, hi = bounds.test_start_ns, bounds.test_end_ns
    else:
        raise ValueError(f"unknown split '{split}'")
    return [e for e in events if lo <= e.ts_recv_ns <= hi]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip() or "uncommitted"
    except Exception:
        return "uncommitted"


def build_manifest(
    run_id: str,
    seed: int,
    theta_id: str,
    data_kind: DataKind,
    source_ids: list[str],
    data_hash: str,
    bounds: SplitBoundaries,
    cost_model_id: str = "default_v1",
    config: dict[str, Any] | None = None,
    metrics_summary: dict[str, float] | None = None,
    sealed_test: bool = True,
) -> ExperimentManifest:
    return ExperimentManifest(
        run_id=run_id,
        code_version=_git_sha(),
        seed=seed,
        theta_id=theta_id,
        data_kind=data_kind,
        source_ids=sorted(set(source_ids)),
        data_hash=data_hash,
        split_boundaries=bounds.to_dict(),
        sealed_test=sealed_test,
        cost_model_id=cost_model_id,
        config=config or {},
        metrics_summary=metrics_summary or {},
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def write_manifest(manifest: ExperimentManifest, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path
