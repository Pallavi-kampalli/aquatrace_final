"""Deterministic unit tests for ultrasonic water-level filtering and rate estimation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.physics.filtering import (
    LevelFilterConfig,
    estimate_level_rate_window,
    filter_water_level_series,
)


def test_rolling_median_and_outlier_rejection_preserve_missing_values() -> None:
    """Reject isolated ultrasonic spikes while preserving missing observations as NaN."""
    timestamps = pd.date_range("2026-01-01T10:00:00+00:00", periods=9, freq="5s")
    # Linear drop of -0.1 cm/s (-0.5 cm per 5s) with one spike (+20 cm) and one NaN
    heights = [50.0, 49.5, 49.0, 68.5, 48.0, np.nan, 47.0, 46.5, 46.0]

    cfg = LevelFilterConfig(
        rolling_median_window=5,
        min_median_samples=3,
        centered_window=False,
        outlier_method="mad",
        outlier_threshold=3.5,
        mad_floor_cm=0.25,
        rate_window_min_samples=4,
    )
    filtered = filter_water_level_series(timestamps, heights, cfg)

    assert bool(filtered["is_outlier"].iloc[3]) is True
    assert math.isnan(filtered["filtered_height_cm"].iloc[3])
    assert math.isnan(filtered["filtered_height_cm"].iloc[5])
    assert bool(filtered["is_outlier"].iloc[5]) is False

    rate = estimate_level_rate_window(filtered["timestamp"], filtered["filtered_height_cm"], cfg)
    assert rate.is_valid is True
    assert rate.valid_sample_count == 7
    assert rate.dh_dt_cm_per_s == pytest.approx(-0.1, abs=1e-9)
    assert rate.dh_dt_m_per_s == pytest.approx(-0.001, abs=1e-11)


def test_irregular_timestamps_use_actual_elapsed_time() -> None:
    """Compute exact dh/dt on non-uniform sampling intervals via elapsed seconds."""
    base = pd.Timestamp("2026-01-01T10:00:00+00:00")
    offsets_s = [0.0, 2.5, 7.0, 15.0, 16.0, 25.0]
    timestamps = [base + pd.Timedelta(seconds=s) for s in offsets_s]
    # Exact linear drop at -0.08 cm/s from 60.0 cm
    heights = [60.0 - 0.08 * s for s in offsets_s]

    cfg = LevelFilterConfig(rolling_median_window=3, min_median_samples=2, rate_window_min_samples=4)
    filtered = filter_water_level_series(timestamps, heights, cfg)
    rate = estimate_level_rate_window(
        filtered["timestamp"],
        filtered["filtered_height_cm"],
        cfg,
        water_level_sigma_cm=0.2,
    )

    assert rate.is_valid is True
    assert rate.time_span_s == pytest.approx(25.0)
    assert rate.dh_dt_cm_per_s == pytest.approx(-0.08, abs=1e-12)
    assert rate.propagated_rate_sigma_cm_per_s is not None and rate.propagated_rate_sigma_cm_per_s > 0.0


def test_minimum_sample_and_time_span_requirements() -> None:
    """Refuse to calculate dh/dt when valid sample count or elapsed time span is too small."""
    base = pd.Timestamp("2026-01-01T10:00:00+00:00")
    timestamps = [base, base + pd.Timedelta(seconds=2), base + pd.Timedelta(seconds=4)]
    heights = [50.0, np.nan, 49.0]

    cfg = LevelFilterConfig(rate_window_min_samples=3, min_rate_time_span_s=1.0)
    rate_few = estimate_level_rate_window(timestamps, heights, cfg)
    assert rate_few.is_valid is False
    assert rate_few.dh_dt_cm_per_s is None
    assert rate_few.reason == "INSUFFICIENT_VALID_SAMPLES"

    tight_ts = [base, base + pd.Timedelta(milliseconds=100), base + pd.Timedelta(milliseconds=200)]
    rate_short = estimate_level_rate_window(tight_ts, [50.0, 49.9, 49.8], cfg)
    assert rate_short.is_valid is False
    assert rate_short.reason == "INSUFFICIENT_TIME_SPAN"
