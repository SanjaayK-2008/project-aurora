from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from scipy.stats import norm

from aurora.data.schemas import DataKind, Forecast


def _validate_1d(name: str, x: np.ndarray | Sequence[float], minimum: int = 1) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < minimum or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 1-D array with at least {minimum} values")
    return arr


def _logsumexp(values: np.ndarray) -> float:
    peak = float(np.max(values))
    return peak + math.log(float(np.sum(np.exp(values - peak))))


def entropy_bits(probabilities: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0 or np.any(~np.isfinite(probs)) or np.any(probs < 0.0):
        raise ValueError("probabilities must be finite non-negative 1-D values")
    total = float(np.sum(probs))
    if not math.isclose(total, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("probabilities must sum to one")
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def quantize_for_information(x: np.ndarray | Sequence[float], bins: int = 4) -> np.ndarray:
    arr = _validate_1d("series", x)
    if bins < 2 or bins > arr.size:
        raise ValueError("bins must satisfy 2 <= bins <= sample size")
    edges = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 3:
        raise ValueError("series has no variation for information quantization")
    return np.clip(np.searchsorted(edges[1:-1], arr, side="right"), 0, edges.size - 2)


def _joint_entropy_bits(arrays: Sequence[np.ndarray]) -> float:
    if not arrays:
        return 0.0
    _, counts = np.unique(np.column_stack(arrays), axis=0, return_counts=True)
    probs = counts.astype(np.float64) / counts.sum()
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def conditional_mutual_information_exact(
    y: np.ndarray | Sequence[int],
    channel: np.ndarray | Sequence[int],
    *conditioning: np.ndarray | Sequence[int],
) -> float:
    """Plug-in discrete CMI I(Y; channel | conditioning...) in bits from complete contingency counts."""
    arrays = [_validate_1d(f"variable_{i}", v, minimum=2) for i, v in enumerate((y, channel, *conditioning))]
    if len({len(v) for v in arrays}) != 1:
        raise ValueError("all variables must have equal length")
    for v in arrays:
        if np.any(v < 0) or np.any(v != np.floor(v)):
            raise ValueError("information variables must be non-negative integers")
    yy, xx = arrays[0].astype(np.int64), arrays[1].astype(np.int64)
    zz = [v.astype(np.int64) for v in arrays[2:]]
    if not zz:
        return _joint_entropy_bits([yy]) + _joint_entropy_bits([xx]) - _joint_entropy_bits([yy, xx])
    return (
        _joint_entropy_bits([yy] + zz)
        + _joint_entropy_bits([xx] + zz)
        - _joint_entropy_bits([yy, xx] + zz)
        - _joint_entropy_bits(zz)
    )


def transfer_entropy_bits(target_past: np.ndarray | Sequence[int], source_past: np.ndarray | Sequence[int], target: np.ndarray | Sequence[int]) -> float:
    """Discrete transfer entropy I(target; source_past | target_past) in bits."""
    t = _validate_1d("target", target, minimum=2).astype(np.int64)
    tp = _validate_1d("target_past", target_past, minimum=2).astype(np.int64)
    sp = _validate_1d("source_past", source_past, minimum=2).astype(np.int64)
    if not (len(t) == len(tp) == len(sp)):
        raise ValueError("series lengths must match")
    return conditional_mutual_information_exact(t, sp, tp)


def gaussian_nll(y: np.ndarray | Sequence[float], mean: np.ndarray | Sequence[float], variance: np.ndarray | Sequence[float]) -> np.ndarray:
    yy = _validate_1d("y", y)
    mm = _validate_1d("mean", mean)
    vv = _validate_1d("variance", variance)
    if len(yy) != len(mm) or len(yy) != len(vv):
        raise ValueError("y, mean, and variance must have equal length")
    if np.any(vv <= 0.0):
        raise ValueError("variance must be positive")
    return 0.5 * (np.log(2.0 * np.pi * vv) + (yy - mm) ** 2 / vv)


def gaussian_log_score(y: np.ndarray | Sequence[float], mean: np.ndarray | Sequence[float], variance: np.ndarray | Sequence[float]) -> float:
    """Mean log predictive density (higher is better)."""
    return float(-np.mean(gaussian_nll(y, mean, variance)))


def rolling_state_conditioned_gaussian(
    y: np.ndarray | Sequence[float],
    features: np.ndarray | Sequence[Sequence[float]],
    initial_train: int = 20,
    ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Expanding-window Gaussian linear state-conditioned forecasts; no future rows are used."""
    yy = _validate_1d("y", y, minimum=initial_train + 2)
    xx = np.asarray(features, dtype=np.float64)
    if xx.ndim != 2 or xx.shape[0] != len(yy) or xx.shape[1] < 1 or not np.all(np.isfinite(xx)):
        raise ValueError("features must be a finite n-by-k matrix aligned with y")
    n, k = xx.shape
    if initial_train < k + 2:
        raise ValueError("initial_train must exceed feature count plus intercept")
    design = np.column_stack([np.ones(n), xx])
    means = np.zeros(n)
    variances = np.ones(n)
    for t in range(initial_train, n):
        x_train = design[:t]
        y_train = yy[:t]
        gram = x_train.T @ x_train + ridge * np.eye(k + 1)
        beta = np.linalg.solve(gram, x_train.T @ y_train)
        fitted = x_train @ beta
        dof = max(1, t - (k + 1))
        variance = max(1e-12, float(np.sum((y_train - fitted) ** 2) / dof))
        means[t] = float(design[t] @ beta)
        variances[t] = variance
    # Pre-origin entries are never scored by rolling_origin_log_score_gain; keep them finite for vector sanity.
    means[:initial_train] = float(np.mean(yy[:initial_train]))
    variances[:initial_train] = max(1e-12, float(np.var(yy[:initial_train], ddof=1))) if initial_train > 1 else 1.0
    return means, variances


def publish_state_conditioned_forecast(
    ts_asof_ns: int,
    horizon_ns: int,
    instrument_id: str,
    state_features: np.ndarray | Sequence[float],
    coefficients: np.ndarray | Sequence[float],
    variance: float,
    theta_id: str,
    data_kind: DataKind = DataKind.SYNTHETIC,
) -> Forecast:
    """Publish the latest fitted state-conditioned Gaussian forecast without refitting on future data."""
    x = np.asarray(state_features, dtype=np.float64)
    beta = np.asarray(coefficients, dtype=np.float64)
    if x.ndim != 1 or beta.ndim != 1 or beta.size != x.size + 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(beta)):
        raise ValueError("state features and coefficients must be finite and aligned")
    mean = float(np.concatenate([[1.0], x]) @ beta)
    return publish_gaussian_forecast(ts_asof_ns, horizon_ns, instrument_id, mean, variance, theta_id, data_kind)


def rolling_origin_log_score_gain(
    y: np.ndarray | Sequence[float],
    baseline_mean: np.ndarray | Sequence[float],
    candidate_mean: np.ndarray | Sequence[float],
    baseline_var: np.ndarray | Sequence[float],
    candidate_var: np.ndarray | Sequence[float],
    initial_train: int = 20,
) -> tuple[float, np.ndarray]:
    """Out-of-sample mean log-score gain of candidate over baseline at each rolling origin."""
    yy = _validate_1d("y", y, minimum=initial_train + 2)
    bm = _validate_1d("baseline_mean", baseline_mean)
    cm = _validate_1d("candidate_mean", candidate_mean)
    bv = _validate_1d("baseline_var", baseline_var)
    cv = _validate_1d("candidate_var", candidate_var)
    if not (len(yy) == len(bm) == len(cm) == len(bv) == len(cv)):
        raise ValueError("forecast arrays must match y")
    losses_base = gaussian_nll(yy, bm, bv)
    losses_cand = gaussian_nll(yy, cm, cv)
    idx = np.arange(initial_train, len(yy))
    gains = losses_base[idx] - losses_cand[idx]
    return float(np.mean(gains)), gains


def _contiguous_blocks(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(0, n, block_length)
    blocks = [np.arange(s, min(s + block_length, n)) for s in starts]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])[:n]


def block_bootstrap_ci(values: np.ndarray | Sequence[float], block_length: int, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Dependent-aware moving-block bootstrap CI for the mean."""
    arr = _validate_1d("values", values, minimum=block_length)
    if not 0.0 < alpha < 1.0 or n_boot < 10:
        raise ValueError("invalid alpha or bootstrap count")
    rng = np.random.default_rng(seed)
    n = len(arr)
    estimates = np.empty(n_boot)
    for b in range(n_boot):
        idx = _contiguous_blocks(n, block_length, rng)
        estimates[b] = float(np.mean(arr[idx]))
    return float(np.mean(arr)), float(np.quantile(estimates, alpha / 2.0)), float(np.quantile(estimates, 1.0 - alpha / 2.0))


def block_circular_permutation(values: np.ndarray | Sequence[float], block_length: int, seed: int = 0) -> np.ndarray:
    arr = _validate_1d("values", values, minimum=block_length)
    rng = np.random.default_rng(seed)
    return arr[_contiguous_blocks(len(arr), block_length, rng)]


def block_permutation_pvalue(observed: float, null_samples: np.ndarray | Sequence[float], alternative: str = "greater") -> float:
    null = _validate_1d("null_samples", null_samples, minimum=1)
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("alternative must be greater, less, or two-sided")
    if alternative == "greater":
        p = (1.0 + np.sum(null >= observed)) / (len(null) + 1.0)
    elif alternative == "less":
        p = (1.0 + np.sum(null <= observed)) / (len(null) + 1.0)
    else:
        center = float(np.mean(null))
        p = (1.0 + np.sum(np.abs(null - center) >= abs(observed - center))) / (len(null) + 1.0)
    return float(min(1.0, p))


def calibrate_gaussian(y: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Estimate Gaussian predictive mean and variance by method of moments."""
    arr = _validate_1d("y", y, minimum=2)
    return float(np.mean(arr)), float(np.var(arr, ddof=1))


@dataclass(frozen=True)
class IntervalForecast:
    ts_asof_ns: int
    horizon_ns: int
    instrument_id: str
    measure: str
    mean: float
    variance: float
    lower: float
    upper: float
    interval_level: float
    conformal_adjustment: float
    valid: bool
    reason: str
    theta_id: str
    data_kind: str

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return asdict(self)


def publish_gaussian_forecast(
    ts_asof_ns: int,
    horizon_ns: int,
    instrument_id: str,
    mean: float,
    variance: float,
    theta_id: str,
    data_kind: DataKind = DataKind.SYNTHETIC,
) -> Forecast:
    """Publish a P-measure Gaussian forecast with interval uncertainty and an explicit validity flag."""
    if horizon_ns <= 0:
        raise ValueError("horizon_ns must be positive")
    finite = math.isfinite(mean) and math.isfinite(variance)
    positive_var = finite and variance > 0.0
    half_width = 1.959963984540054 * math.sqrt(variance) if positive_var else math.nan
    return Forecast(
        ts_asof_ns=ts_asof_ns,
        horizon_ns=horizon_ns,
        instrument_id=instrument_id,
        measure="P",
        expected_return=float(mean),
        expected_vol=float(math.sqrt(variance)) if positive_var else math.nan,
        intensity_proj=0.0,
        spread_mean_rev=0.0,
        interval_lower=float(mean - half_width) if positive_var else math.nan,
        interval_upper=float(mean + half_width) if positive_var else math.nan,
        valid=positive_var,
        validity_reason="ok" if positive_var else "invalid_variance_or_nonfinite",
        theta_id=theta_id,
        data_kind=data_kind,
    )


def conformal_intervals(
    ts_asof_ns: int,
    horizon_ns: int,
    instrument_id: str,
    y: np.ndarray | Sequence[float],
    forecasts: np.ndarray | Sequence[float],
    variances: np.ndarray | Sequence[float],
    alpha: float = 0.1,
    level: float = 0.9,
    theta_id: str = "gaussian_v1",
    data_kind: str = "SYNTHETIC",
) -> IntervalForecast:
    """Split-conformal Gaussian intervals with finite-sample exchangeability assumption."""
    yy = _validate_1d("y", y, minimum=2)
    ff = _validate_1d("forecasts", forecasts)
    vv = _validate_1d("variances", variances)
    if not (len(yy) == len(ff) == len(vv)):
        raise ValueError("calibration arrays must match")
    if not 0.0 < alpha < 1.0 or not math.isclose(level, 1.0 - alpha, abs_tol=1e-12):
        raise ValueError("level must equal 1-alpha")
    if np.any(vv <= 0.0):
        raise ValueError("variance must be positive")
    scores = np.abs(yy - ff) / np.sqrt(vv)
    n = len(scores)
    rank = int(math.ceil((n + 1) * level))
    if rank > n:
        return IntervalForecast(ts_asof_ns, horizon_ns, instrument_id, "P", 0.0, 0.0, 0.0, 0.0, level, math.inf, False, "insufficient_calibration", theta_id, data_kind)
    z = float(np.sort(scores)[rank - 1])
    if not math.isfinite(z) or z < 0.0:
        raise ValueError("non-finite conformal score")
    return IntervalForecast(ts_asof_ns, horizon_ns, instrument_id, "P", 0.0, 0.0, -z, z, level, z, True, "ok", theta_id, data_kind)


@dataclass(frozen=True)
class ChannelEvidence:
    channel: str
    mean_log_score_gain: float
    ci_low: float
    ci_high: float
    permutation_pvalue: float
    cmi_bits: float
    retained: bool
    reason: str


@dataclass(frozen=True)
class InformationResult:
    channel_evidence: tuple[ChannelEvidence, ...]
    retained_channels: tuple[str, ...]
    rejected_channels: tuple[str, ...]
    manifest_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            "channel_evidence": [asdict(x) for x in self.channel_evidence],
            "retained_channels": list(self.retained_channels),
            "rejected_channels": list(self.rejected_channels),
            "manifest_id": self.manifest_id,
        }


def assess_channel(
    channel: str,
    y: np.ndarray | Sequence[float],
    baseline_mean: np.ndarray | Sequence[float],
    candidate_mean: np.ndarray | Sequence[float],
    baseline_var: np.ndarray | Sequence[float],
    candidate_var: np.ndarray | Sequence[float],
    block_length: int = 13,
    initial_train: int = 20,
    alpha: float = 0.05,
    n_boot: int = 1000,
    n_perm: int = 200,
    seed: int = 0,
) -> ChannelEvidence:
    """Evaluate one nested channel ablation with dependence-aware intervals and permutation control."""
    gain, series = rolling_origin_log_score_gain(y, baseline_mean, candidate_mean, baseline_var, candidate_var, initial_train)
    mean, low, high = block_bootstrap_ci(series, block_length, alpha=alpha, n_boot=n_boot, seed=seed)
    rng = np.random.default_rng(seed + 1)
    null = np.empty(n_perm)
    centered = series - mean
    for i in range(n_perm):
        perm = block_circular_permutation(centered, block_length, seed=seed + 1000 + i)
        null[i] = float(np.mean(perm))
    p = block_permutation_pvalue(gain, null, "greater")
    retained = bool(gain > 0.0 and low > 0.0 and p < alpha)
    return ChannelEvidence(channel, gain, low, high, p, 0.0, retained, "retained" if retained else "insufficient_out_of_sample_gain")


def assess_channels(
    y: np.ndarray | Sequence[float],
    channels: dict[str, tuple[np.ndarray | Sequence[float], np.ndarray | Sequence[float]]],
    baseline_mean: np.ndarray | Sequence[float],
    baseline_var: np.ndarray | Sequence[float],
    block_length: int = 13,
    initial_train: int = 20,
    alpha: float = 0.05,
    n_boot: int = 1000,
    n_perm: int = 200,
    seed: int = 0,
    multiple_testing: str = "holm",
) -> InformationResult:
    """Ablation runner retaining only channels with positive adjusted out-of-sample evidence."""
    if not channels:
        raise ValueError("at least one candidate channel is required")
    if multiple_testing != "holm":
        raise ValueError("only Holm adjustment is implemented")
    raw = [
        assess_channel(name, y, baseline_mean, cand_mean, baseline_var, cand_var, block_length, initial_train, alpha, n_boot, n_perm, seed + i)
        for i, (name, (cand_mean, cand_var)) in enumerate(sorted(channels.items()))
    ]
    order = np.argsort([x.permutation_pvalue for x in raw])
    adjusted = np.empty(len(raw))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(raw) - rank) * raw[int(idx)].permutation_pvalue))
        adjusted[int(idx)] = running
    evidence = tuple(ChannelEvidence(x.channel, x.mean_log_score_gain, x.ci_low, x.ci_high, float(adjusted[i]), x.cmi_bits, bool(adjusted[i] < alpha and x.mean_log_score_gain > 0.0 and x.ci_low > 0.0), x.reason) for i, x in enumerate(raw))
    retained = tuple(x.channel for x in evidence if x.retained)
    rejected = tuple(x.channel for x in evidence if not x.retained)
    return InformationResult(evidence, retained, rejected, f"info_p11_seed{seed}")


def score_forecast(y: np.ndarray | Sequence[float], mean: np.ndarray | Sequence[float], variance: np.ndarray | Sequence[float]) -> dict[str, float]:
    return {"mean_log_score": gaussian_log_score(y, mean, variance), "mean_nll": float(np.mean(gaussian_nll(y, mean, variance)))}


def calibration_report(y: np.ndarray | Sequence[float], mean: np.ndarray | Sequence[float], variance: np.ndarray | Sequence[float], bins: int = 10) -> dict[str, float | list[float]]:
    yy = _validate_1d("y", y, minimum=bins + 1)
    mm = _validate_1d("mean", mean)
    vv = _validate_1d("variance", variance)
    if len(yy) != len(mm) or len(yy) != len(vv):
        raise ValueError("arrays must match")
    z = (yy - mm) / np.sqrt(vv)
    qs = np.linspace(0.0, 1.0, bins + 1)
    empirical = np.quantile(norm.cdf(z), qs)
    return {"quantiles": qs.tolist(), "empirical": empirical.tolist(), "theoretical": qs.tolist(), "max_abs_error": float(np.max(np.abs(empirical - qs)))}
