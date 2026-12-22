"""Targeted tests for OptionForge Python calibration & quote hygiene."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from aurora.calibration.optionforge_cal import (  # noqa: E402
    OptionQuote,
    filter_option_quotes,
    fit_svi_slice,
    svi_total_variance,
)


def test_quote_hygiene_counts() -> None:
    quotes = [
        OptionQuote("C1", 100.0, 1.0, 100.0, 0.95, 9.0, 10.0, True, 0.5),
        OptionQuote("C2", 100.0, 1.0, 100.0, 0.95, 9.0, 10.0, True, 10.0),  # stale
        OptionQuote("C3", 100.0, 1.0, 100.0, 0.95, 11.0, 10.0, True, 0.5),  # crossed
        OptionQuote("C4", 100.0, 1.0, 100.0, 0.95, 110.0, 112.0, True, 0.5),  # arb bound
        OptionQuote("C5", 100.0, 1.0, 100.0, 0.95, -1.0, 2.0, True, 0.5),  # non-positive
    ]
    ok, counts = filter_option_quotes(quotes, max_age_s=5.0)
    assert len(ok) == 1 and ok[0].instrument_id == "C1"
    assert counts == {"stale": 1, "crossed": 1, "non_positive": 1, "arb_bound": 1}


def test_svi_slice_recovery_synthetic() -> None:
    k = np.linspace(-0.5, 0.5, 11)
    true_p = np.array([0.02, 0.08, -0.45, 0.02, 0.14])
    w_obs = svi_total_variance(k, true_p)
    fit = fit_svi_slice(k, w_obs)
    assert fit["converged"] is True
    assert fit["rmse"] < 1e-6
    assert fit["butterfly_arbitrage_free"] is True
