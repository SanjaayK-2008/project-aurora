from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

from aurora.eval.benchmarks import (  # noqa: E402
    benchmark_report,
    list_experiments,
    run_all_benchmarks,
    run_benchmark,
)


def test_ten_experiments_registered() -> None:
    exps = list_experiments()
    assert len(exps) == 10
    assert "hawkes_vs_poisson" in exps
    assert "fixed_vs_adaptive_mm" in exps


def test_unknown_experiment_rejected() -> None:
    with pytest.raises(ValueError):
        run_benchmark("does_not_exist")


@pytest.mark.parametrize("exp_id", list_experiments())
def test_each_experiment_completes_with_honest_fields(exp_id: str) -> None:
    r = run_benchmark(exp_id, seed=0, scale="test")
    assert r.status == "COMPLETED"
    assert r.data_kind == "SYNTHETIC"
    assert r.runtime_s >= 0.0
    assert isinstance(r.limitations, list) and len(r.limitations) >= 1
    assert r.winner in {"hawkes", "poisson", "marked", "unmarked", "heston", "sabr",
                        "rough", "static", "dynamic", "ou", "regime", "optimized",
                        "twap", "tie", "mixed", "historical", "evt", "standard", "dro",
                        "adaptive", "fixed", "see_metrics"}
    d = r.to_dict()
    json.dumps(d)  # must be JSON-serializable for report persistence


def test_hawkes_vs_poisson_reports_both_sides() -> None:
    r = run_benchmark("hawkes_vs_poisson", seed=0, scale="test")
    m = r.metrics
    assert "mean_delta_loglik_hawkes_minus_poisson" in m
    assert m["n_seeds"] == 3
    assert len(m["per_seed_delta_loglik"]) == 3
    assert 0 <= m["seeds_hawkes_wins"] <= 3


def test_marked_vs_unmarked_reports_seed_distribution() -> None:
    r = run_benchmark("marked_vs_unmarked", seed=0, scale="test")
    m = r.metrics
    assert m["n_seeds"] == 3
    assert 0 <= m["seeds_marked_wins"] <= 3
    assert len(m["per_seed_delta_ll"]) == 3


def test_evt_experiment_handles_supported_flag() -> None:
    r = run_benchmark("standard_vs_evt", seed=0, scale="test")
    assert "evt_supported" in r.metrics
    assert "oos_exceed_hist" in r.metrics and "oos_exceed_evt" in r.metrics


def test_execution_experiment_uses_common_random_numbers() -> None:
    r = run_benchmark("twap_vs_optimized_exec", seed=0, scale="test")
    m = r.metrics
    assert "se_diff" in m and "t_stat" in m
    assert m["solver_success"] is True


def test_all_benchmarks_report_aggregates() -> None:
    results = run_all_benchmarks(seed=0, scale="test")
    assert len(results) == 10
    rep = benchmark_report(results)
    assert rep["n_experiments"] == 10
    assert rep["completed"] == 10
    assert rep["data_kind"] == "SYNTHETIC"
    assert "winner_counts" in rep
    json.dumps(rep)
