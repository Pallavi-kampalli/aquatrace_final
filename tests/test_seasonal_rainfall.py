"""Tests verifying repeated rainfall observations do not inflate daily or rolling totals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.processing.seasonal_features import (
    build_seasonal_groundwater_dataset,
    extract_consistent_daily_rainfall,
)


def _make_wells() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "well_id": "AQW-001",
                "region_id": "TG_REG_NORTH",
                "baseline_resting_water_depth_m": 20.0,
            },
            {
                "well_id": "AQW-002",
                "region_id": "TG_REG_NORTH",
                "baseline_resting_water_depth_m": 22.0,
            },
        ]
    )


def _make_monitoring_from_daily(daily_spec: list[tuple[str, str, str, float, int]]) -> pd.DataFrame:
    """Create monitoring rows repeating `rain_mm` `n_repeats` times per (well_id, date)."""
    rows = []
    for wid, reg, date_str, rain_mm, n_repeats in daily_spec:
        for k in range(n_repeats):
            hour = (k * 15) // 60
            minute = (k * 15) % 60
            rows.append(
                {
                    "timestamp": f"{date_str}T{hour:02d}:{minute:02d}:00+05:30",
                    "well_id": wid,
                    "region_id": reg,
                    "rainfall_mm": rain_mm,
                }
            )
    return pd.DataFrame(rows)


def test_repeated_rainfall_not_summed_across_readings() -> None:
    """96 repeated readings of 12.5 mm on one day must yield daily_rainfall_mm == 12.5, not 1200.0."""
    mon_df = _make_monitoring_from_daily(
        [
            ("AQW-001", "TG_REG_NORTH", "2025-07-01", 12.5, 96),
            ("AQW-001", "TG_REG_NORTH", "2025-07-02", 0.0, 96),
            ("AQW-002", "TG_REG_NORTH", "2025-07-01", 7.25, 120),
            ("AQW-002", "TG_REG_NORTH", "2025-07-02", 3.0, 48),
        ]
    )
    daily = extract_consistent_daily_rainfall(mon_df)

    val_w1_d1 = daily.loc[(daily["well_id"] == "AQW-001") & (daily["date"] == "2025-07-01"), "daily_rainfall_mm"].iloc[0]
    val_w2_d1 = daily.loc[(daily["well_id"] == "AQW-002") & (daily["date"] == "2025-07-01"), "daily_rainfall_mm"].iloc[0]
    assert val_w1_d1 == pytest.approx(12.5)
    assert val_w2_d1 == pytest.approx(7.25)


def test_inconsistent_rainfall_within_well_date_raises() -> None:
    """Different rainfall_mm values within the same (well_id, date) must raise ValueError."""
    mon_df = pd.DataFrame(
        [
            {"timestamp": "2025-06-15T00:00:00+05:30", "well_id": "AQW-001", "region_id": "TG_REG_NORTH", "rainfall_mm": 10.0},
            {"timestamp": "2025-06-15T00:15:00+05:30", "well_id": "AQW-001", "region_id": "TG_REG_NORTH", "rainfall_mm": 14.5},
        ]
    )
    with pytest.raises(ValueError, match="Inconsistent rainfall_mm"):
        extract_consistent_daily_rainfall(mon_df)


def test_nan_and_repeated_rainfall_consistency() -> None:
    """Null readings alongside consistent non-null rainfall on the same day should pass."""
    mon_df = pd.DataFrame(
        [
            {"timestamp": "2025-06-15T00:00:00+05:30", "well_id": "AQW-001", "region_id": "TG_REG_NORTH", "rainfall_mm": np.nan},
            {"timestamp": "2025-06-15T00:15:00+05:30", "well_id": "AQW-001", "region_id": "TG_REG_NORTH", "rainfall_mm": 8.4},
            {"timestamp": "2025-06-15T00:30:00+05:30", "well_id": "AQW-001", "region_id": "TG_REG_NORTH", "rainfall_mm": 8.4},
        ]
    )
    daily = extract_consistent_daily_rainfall(mon_df)
    assert daily["daily_rainfall_mm"].iloc[0] == pytest.approx(8.4)


def test_rolling_7d_30d_monthly_and_unrelated_features() -> None:
    """Verify rolling 7-day, rolling 30-day, monthly totals across month boundary and unrelated features."""
    wells_df = _make_wells()
    # 10 days spanning June 28 -> July 7, with repeated observations per day
    dates = pd.date_range("2025-06-28", "2025-07-07", freq="D").strftime("%Y-%m-%d").tolist()
    rain_w1 = [10.0, 0.0, 5.0, 2.0, 0.0, 0.0, 4.0, 1.0, 3.0, 6.0]
    rain_w2 = [1.0] * len(dates)

    spec = []
    fp_rows = []
    for d_str, r1, r2 in zip(dates, rain_w1, rain_w2):
        # Mix variable repeat counts (e.g. 96 vs 110 high-freq points) to ensure cadence invariance
        spec.append(("AQW-001", "TG_REG_NORTH", d_str, r1, 96))
        spec.append(("AQW-002", "TG_REG_NORTH", d_str, r2, 110))
        fp_rows.append({"well_id": "AQW-001", "observation_date": d_str, "resting_water_level_m": 20.5})
        fp_rows.append({"well_id": "AQW-002", "observation_date": d_str, "resting_water_level_m": 22.8})

    mon_df = _make_monitoring_from_daily(spec)
    fp_df = pd.DataFrame(fp_rows)
    out = build_seasonal_groundwater_dataset(mon_df, fp_df, wells_df)

    w1 = out[out["well_id"] == "AQW-001"].sort_values("date").reset_index(drop=True)

    # Daily values must equal rain_w1 exactly (no inflation by 96x)
    assert np.allclose(w1["daily_rainfall_mm"], rain_w1)

    # Monthly rainfall resets on 2025-07-01
    # June: 28->10, 29->10, 30->15; July: 1->2, 2->2, 3->2, 4->6, 5->7, 6->10, 7->16
    expected_monthly = [10.0, 10.0, 15.0, 2.0, 2.0, 2.0, 6.0, 7.0, 10.0, 16.0]
    assert np.allclose(w1["monthly_rainfall_mm"], expected_monthly)

    # Rolling 7-day sum on 2025-07-07 (index 9: indices 3..9 = [2, 0, 0, 4, 1, 3, 6] -> sum = 16.0)
    assert w1.loc[9, "rolling_7_day_rainfall_mm"] == pytest.approx(16.0)
    # Rolling 7-day sum on 2025-07-04 (index 6: indices 0..6 = [10, 0, 5, 2, 0, 0, 4] -> sum = 21.0)
    assert w1.loc[6, "rolling_7_day_rainfall_mm"] == pytest.approx(21.0)

    # Rolling 30-day sum on 2025-07-07 (all 10 days = sum(rain_w1) = 31.0)
    assert w1.loc[9, "cumulative_30_day_rainfall_mm"] == pytest.approx(31.0)

    # Unrelated features remain accurate
    assert (w1["nearby_well_count"] == 1).all()
    assert np.allclose(w1["nearby_well_average_depth_m"], 22.8)
    assert w1.loc[0, "seasonal_period"] == "SOUTHWEST_MONSOON"
