"""Causal water-level noise filtering and timestamp-aware rate estimation.

Applies strictly causal filtering (past observations only; no future leakage) on
continuous time series using rolling median/MAD or past-only z-score outlier
rejection, explicit NaN preservation, gap bounds, and OLS slope estimation over
actual elapsed time.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from src.physics.calibration import CM_PER_M, _is_finite_number

MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class LevelFilterConfig:
    """Configuration for causal ultrasonic water-height filtering and rate estimation.

    Attributes:
        rolling_median_window: Number of past valid observations in the causal baseline window.
        min_median_samples: Minimum past valid observations required before rejecting outliers.
        centered_window: Must remain False so live/causal filtering never uses future samples.
        outlier_method: ``"mad"``, ``"zscore"``, or ``"none"``.
        outlier_threshold: Rejection multiplier against local spread.
        mad_floor_cm: Minimum scale floor in cm so steady quantized readings are not
            flagged by tiny rounding deviations.
        rate_window_min_samples: Minimum valid filtered samples to compute dh/dt or dV/dt.
        min_rate_time_span_s: Minimum elapsed seconds across valid samples for rate estimation.
        max_rate_sample_gap_s: Optional maximum allowed gap (s) between consecutive valid
            level samples inside a derivative window.
    """

    rolling_median_window: int = 5
    min_median_samples: int = 3
    centered_window: bool = False
    outlier_method: Literal["mad", "zscore", "none"] = "mad"
    outlier_threshold: float = 3.5
    mad_floor_cm: float = 0.25
    rate_window_min_samples: int = 3
    min_rate_time_span_s: float = 1.0
    max_rate_sample_gap_s: float | None = None

    def __post_init__(self) -> None:
        if self.rolling_median_window < 1:
            raise ValueError("rolling_median_window must be >= 1.")
        if self.min_median_samples < 2 and self.outlier_method == "zscore":
            raise ValueError("min_median_samples must be >= 2 when outlier_method='zscore'.")
        if self.min_median_samples < 1 or self.min_median_samples > self.rolling_median_window:
            raise ValueError("min_median_samples must be between 1 and rolling_median_window.")
        if self.centered_window:
            raise ValueError("centered_window must be False; live causal filtering cannot use future samples.")
        if self.outlier_method not in {"mad", "zscore", "none"}:
            raise ValueError("outlier_method must be 'mad', 'zscore', or 'none'.")
        if not _is_finite_number(self.outlier_threshold) or float(self.outlier_threshold) <= 0.0:
            raise ValueError("outlier_threshold must be finite and > 0.")
        if not _is_finite_number(self.mad_floor_cm) or float(self.mad_floor_cm) <= 0.0:
            raise ValueError("mad_floor_cm must be finite and > 0.")
        if self.rate_window_min_samples < 2:
            raise ValueError("rate_window_min_samples must be >= 2.")
        if not _is_finite_number(self.min_rate_time_span_s) or float(self.min_rate_time_span_s) <= 0.0:
            raise ValueError("min_rate_time_span_s must be finite and > 0.")
        if self.max_rate_sample_gap_s is not None:
            if not _is_finite_number(self.max_rate_sample_gap_s) or float(self.max_rate_sample_gap_s) <= 0.0:
                raise ValueError("max_rate_sample_gap_s must be finite and > 0 when provided.")


@dataclass(frozen=True)
class LevelRateEstimate:
    """Timestamp-aware ordinary least squares estimate of height or volume slope."""

    dh_dt_cm_per_s: float | None
    dh_dt_m_per_s: float | None
    valid_sample_count: int
    time_span_s: float
    propagated_rate_sigma_cm_per_s: float | None
    is_valid: bool
    reason: str


def _parse_timestamps_to_elapsed_s(
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Parse timestamps strictly and convert to elapsed seconds from first timestamp."""
    ts_idx = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="raise"))
    if ts_idx.isna().any():
        raise ValueError("Timestamps contain NaT values.")
    if len(ts_idx) == 0:
        return ts_idx, np.array([], dtype=float)
    elapsed_s = (ts_idx - ts_idx[0]).total_seconds().to_numpy(dtype=float)
    if np.any(np.diff(elapsed_s) < 0.0):
        raise ValueError("Timestamps must be chronologically non-decreasing.")
    return ts_idx, elapsed_s


def filter_water_level_series(
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    water_height_cm: Sequence[float | None] | pd.Series | np.ndarray,
    config: LevelFilterConfig | None = None,
) -> pd.DataFrame:
    """Apply strictly causal rolling outlier filtering without future leakage or imputation.

    Tests sample ``i`` only against previously accepted past observations (never ``i``
    itself and never future samples ``> i``) so extreme spikes cannot inflate either the
    MAD or z-score baseline. A consecutive-deviation guard allows permanent step/ramp
    transitions to recover within ``min_median_samples`` samples. Missing inputs remain NaN.
    """
    cfg = config or LevelFilterConfig()
    ts_idx, elapsed_s = _parse_timestamps_to_elapsed_s(timestamps)
    raw = pd.to_numeric(pd.Series(water_height_cm, dtype="float64"), errors="coerce")
    if len(raw) != len(ts_idx):
        raise ValueError("timestamps and water_height_cm must have equal length.")

    raw_arr = np.where(np.isfinite(raw.to_numpy(dtype=float)), raw.to_numpy(dtype=float), np.nan)
    n = len(raw_arr)
    rolling_med_out = np.full(n, np.nan, dtype=float)
    is_outlier_out = np.zeros(n, dtype=bool)
    filtered_out = np.full(n, np.nan, dtype=float)

    past_accepted: deque[float] = deque(maxlen=cfg.rolling_median_window)
    pending_shift: deque[float] = deque(maxlen=cfg.rolling_median_window)
    pending_sign = 0
    last_valid_elapsed_s: float | None = None

    for idx in range(n):
        val = raw_arr[idx]
        if not math.isfinite(val):
            # Missing observation stays NaN and resets consecutive step-shift tracking
            pending_shift.clear()
            pending_sign = 0
            continue

        t_curr = float(elapsed_s[idx])
        if (
            cfg.max_rate_sample_gap_s is not None
            and last_valid_elapsed_s is not None
            and (t_curr - last_valid_elapsed_s) > float(cfg.max_rate_sample_gap_s)
        ):
            # Do not classify post-gap readings against stale pre-gap baselines
            past_accepted.clear()
            pending_shift.clear()
            pending_sign = 0
        last_valid_elapsed_s = t_curr

        if len(past_accepted) >= cfg.min_median_samples:
            hist = np.asarray(past_accepted, dtype=float)
            hist_med = float(np.median(hist))
            rolling_med_out[idx] = hist_med

            if cfg.outlier_method == "none":
                filtered_out[idx] = val
                past_accepted.append(val)
                continue

            if cfg.outlier_method == "mad":
                center = hist_med
                mad = float(np.median(np.abs(hist - center)))
                scale = max(MAD_TO_SIGMA * mad, cfg.mad_floor_cm)
            else:  # causal zscore using strictly past observations (val excluded)
                center = float(np.mean(hist))
                std = float(np.std(hist, ddof=1)) if len(hist) >= 2 else 0.0
                scale = max(std, cfg.mad_floor_cm)

            deviation = val - center
            if abs(deviation) > cfg.outlier_threshold * scale:
                sign = 1 if deviation > 0.0 else -1
                if sign == pending_sign:
                    pending_shift.append(val)
                else:
                    pending_sign = sign
                    pending_shift.clear()
                    pending_shift.append(val)

                # Permanent shift recovery if min_median_samples consecutive same-sign deviations occur
                if len(pending_shift) >= cfg.min_median_samples:
                    past_accepted.clear()
                    for shifted_val in pending_shift:
                        past_accepted.append(shifted_val)
                    pending_shift.clear()
                    pending_sign = 0
                    is_outlier_out[idx] = False
                    filtered_out[idx] = val
                else:
                    is_outlier_out[idx] = True
                    filtered_out[idx] = np.nan
                continue

        # Inlier or initial baseline warmup (< min_median_samples past values)
        pending_shift.clear()
        pending_sign = 0
        filtered_out[idx] = val
        past_accepted.append(val)
        if len(past_accepted) >= cfg.min_median_samples and math.isnan(rolling_med_out[idx]):
            rolling_med_out[idx] = float(np.median(np.asarray(past_accepted, dtype=float)))

    return pd.DataFrame(
        {
            "timestamp": ts_idx,
            "elapsed_s": elapsed_s,
            "raw_height_cm": raw_arr,
            "rolling_median_cm": rolling_med_out,
            "is_outlier": is_outlier_out,
            "filtered_height_cm": filtered_out,
        }
    )


def estimate_ols_slope_window(
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    values: Sequence[float | None] | pd.Series | np.ndarray,
    config: LevelFilterConfig | None = None,
    measurement_sigma: float | None = None,
) -> tuple[float | None, int, float, float | None, bool, str]:
    """Generic timestamp-aware OLS slope dY/dt estimator with sample, span, and gap checks."""
    cfg = config or LevelFilterConfig()
    if measurement_sigma is not None:
        if not _is_finite_number(measurement_sigma) or float(measurement_sigma) < 0.0:
            raise ValueError("measurement_sigma must be finite and >= 0 when provided.")

    _, elapsed_s = _parse_timestamps_to_elapsed_s(timestamps)
    arr = pd.to_numeric(pd.Series(values, dtype="float64"), errors="coerce").to_numpy(dtype=float)
    if len(arr) != len(elapsed_s):
        raise ValueError("timestamps and values must have equal length.")

    valid_mask = np.isfinite(elapsed_s) & np.isfinite(arr)
    valid_count = int(valid_mask.sum())
    if valid_count < cfg.rate_window_min_samples:
        span_s = float(elapsed_s[valid_mask][-1] - elapsed_s[valid_mask][0]) if valid_count >= 2 else 0.0
        return None, valid_count, span_s, None, False, "INSUFFICIENT_VALID_SAMPLES"

    t_valid = elapsed_s[valid_mask]
    y_valid = arr[valid_mask]
    time_span_s = float(t_valid[-1] - t_valid[0])
    if time_span_s < cfg.min_rate_time_span_s:
        return None, valid_count, time_span_s, None, False, "INSUFFICIENT_TIME_SPAN"

    if cfg.max_rate_sample_gap_s is not None and len(t_valid) >= 2:
        max_gap_s = float(np.max(np.diff(t_valid)))
        if max_gap_s > float(cfg.max_rate_sample_gap_s):
            return None, valid_count, time_span_s, None, False, "SAMPLING_GAP_EXCEEDS_MAX"

    t_centered = t_valid - np.mean(t_valid)
    s_tt = float(np.sum(t_centered * t_centered))
    if not math.isfinite(s_tt) or s_tt <= 0.0:
        return None, valid_count, time_span_s, None, False, "DEGENERATE_TIMESTAMPS"

    y_centered = y_valid - np.mean(y_valid)
    slope = float(np.sum(t_centered * y_centered) / s_tt)
    propagated_sigma = (
        float(measurement_sigma) / math.sqrt(s_tt) if measurement_sigma is not None else None
    )
    return slope, valid_count, time_span_s, propagated_sigma, True, "OK"


def estimate_level_rate_window(
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    filtered_height_cm: Sequence[float | None] | pd.Series | np.ndarray,
    config: LevelFilterConfig | None = None,
    water_level_sigma_cm: float | None = None,
) -> LevelRateEstimate:
    """Estimate timestamp-aware water-level rate dh/dt over valid filtered samples."""
    slope, valid_count, time_span_s, sigma_slope, is_valid, reason = estimate_ols_slope_window(
        timestamps=timestamps,
        values=filtered_height_cm,
        config=config,
        measurement_sigma=water_level_sigma_cm,
    )
    return LevelRateEstimate(
        dh_dt_cm_per_s=slope,
        dh_dt_m_per_s=(slope / CM_PER_M) if slope is not None else None,
        valid_sample_count=valid_count,
        time_span_s=time_span_s,
        propagated_rate_sigma_cm_per_s=sigma_slope,
        is_valid=is_valid,
        reason=reason,
    )
