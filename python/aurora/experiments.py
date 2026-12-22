"""Local persistence for reproducible research experiment results."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .data.schemas import ExperimentManifest
from .eval.replay import ReplayResult


class ExperimentStore:
    """Store complete experiment snapshots atomically under unique run IDs.

    Supports listing, retrieval, pairwise comparison and version lineage so
    that changes in code, parameters or datasets produce distinguishable,
    auditable experiment versions.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS experiments "
                       "(run_id TEXT PRIMARY KEY, manifest TEXT NOT NULL, results TEXT NOT NULL)")

    def save(self, manifest: ExperimentManifest, results: dict[str, ReplayResult]) -> None:
        manifest_json = json.dumps(manifest.to_dict(), sort_keys=True, allow_nan=False)
        result_json = json.dumps({k: v.to_dict() for k, v in results.items()},
                                 sort_keys=True, allow_nan=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO experiments (run_id, manifest, results) VALUES (?, ?, ?)",
                       (manifest.run_id, manifest_json, result_json))

    def load(self, run_id: str) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT manifest, results FROM experiments WHERE run_id = ?",
                             (run_id,)).fetchone()
        if row is None:
            return None
        return {"manifest": json.loads(row[0]), "results": json.loads(row[1])}

    def list(self) -> list[dict[str, Any]]:
        """Summaries of all stored experiments, newest first."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT run_id, manifest FROM experiments ORDER BY run_id DESC").fetchall()
        out: list[dict[str, Any]] = []
        for run_id, manifest_json in rows:
            m = json.loads(manifest_json)
            out.append({
                "run_id": run_id,
                "created_at_utc": m.get("created_at_utc", ""),
                "code_version": m.get("code_version", ""),
                "data_kind": m.get("data_kind", ""),
                "theta_id": m.get("theta_id", ""),
                "data_hash": m.get("data_hash", ""),
                "seed": m.get("seed", 0),
                "cost_model_id": m.get("cost_model_id", ""),
                "sealed_test": m.get("sealed_test", False),
                "metric_keys": sorted((m.get("metrics_summary") or {}).keys()),
            })
        return out

    def versions(self, theta_id: str) -> list[dict[str, Any]]:
        """All stored runs for a given theta (parameter set), oldest first.

        Changing code_version, data_hash or seed within the same theta_id
        produces distinguishable entries here.
        """
        runs = [r for r in self.list() if r["theta_id"] == theta_id]
        runs.sort(key=lambda r: (r["created_at_utc"], r["run_id"]))
        return runs

    def compare(self, run_id_a: str, run_id_b: str) -> dict[str, Any]:
        """Side-by-side comparison of two stored experiments.

        Returns manifest-level differences plus per-result numeric metric
        deltas for every result key present in both runs.
        """
        a = self.load(run_id_a)
        b = self.load(run_id_b)
        if a is None or b is None:
            raise KeyError("one or both run_ids are not stored")
        ma, mb = a["manifest"], b["manifest"]
        manifest_diff = {
            k: {"a": ma.get(k), "b": mb.get(k)}
            for k in ("code_version", "data_kind", "theta_id", "data_hash",
                      "cost_model_id", "seed", "sealed_test")
            if ma.get(k) != mb.get(k)
        }
        metric_diffs: dict[str, dict[str, float]] = {}
        for key in sorted(set(a["results"]) & set(b["results"])):
            ra, rb = a["results"][key], b["results"][key]
            nums_a = {k: v for k, v in ra.items() if isinstance(v, (int, float))}
            nums_b = {k: v for k, v in rb.items() if isinstance(v, (int, float))}
            common = sorted(set(nums_a) & set(nums_b))
            if common:
                metric_diffs[key] = {
                    m: float(nums_b[m] - nums_a[m]) for m in common
                }
        return {
            "run_a": run_id_a, "run_b": run_id_b,
            "manifest_differences": manifest_diff,
            "metric_deltas_b_minus_a": metric_diffs,
            "same_data": ma.get("data_hash") == mb.get("data_hash"),
            "same_theta": ma.get("theta_id") == mb.get("theta_id"),
            "same_code": ma.get("code_version") == mb.get("code_version"),
        }
