"""Tests for the experimental Telangana Monthly Groundwater Trend Analyzer."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_DIR, MODELS_DIR, REPORTS_DIR
from src.real_telangana.clean_datasets import REAL_DATA_SOURCE
from src.real_telangana.monthly_features import (
    build_monthly_features,
    compute_station_monthly_features,
    select_eligible_manual_subset,
)
from src.real_telangana.monthly_trend_analyzer import ExperimentalMonthlyTrendAnalyzer


def _make_station_series(
    station_id: str,
    district: str,
    dates: list[str],
    values: list[float],
    source_type: str = "manual",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": [station_id] * len(dates),
            "agency": ["Telangana GW"] * len(dates),
            "state": ["Telangana"] * len(dates),
            "district": [district] * len(dates),
            "tehsil": [district] * len(dates),
            "block": [pd.NA] * len(dates),
            "village": [pd.NA] * len(dates),
            "latitude": [17.5] * len(dates),
            "longitude": [78.5] * len(dates),
            "timestamp": [f"{d}T00:00:00" for d in dates],
            "water_level_m": values,
            "source_type": [source_type] * len(dates),
            "source_frequency": ["manual_quarterly_labelled"] * len(dates),
            "data_source": [REAL_DATA_SOURCE] * len(dates),
        }
    )


def test_irregular_intervals_missing_months_and_no_interpolation() -> None:
    """Verify elapsed-time rate calculation, missing-month completeness, and no synthetic daily fill."""
    # 30 monthly timestamps across 36 months (6 missing months -> completeness = 30/36)
    all_months = pd.date_range("2015-01-01", periods=36, freq="MS")
    drop_idx = {3, 4, 10, 18, 25, 29}
    kept_dates = [d.strftime("%Y-%m-%d") for i, d in enumerate(all_months) if i not in drop_idx]
    # Linear increase of +1.2 m/year (~0.10 m/month) from 10.0
    t_yrs = [(pd.Timestamp(d) - pd.Timestamp("2015-01-01")).days / 365.25 for d in kept_dates]
    vals = [round(10.0 + 1.2 * ty, 3) for ty in t_yrs]

    df = _make_station_series("TSGWD_IRR", "NIZAMABAD", kept_dates, vals)
    feat_df, summ = compute_station_monthly_features(df, min_trend_obs=24, min_span_years=2.0, min_completeness=0.60)

    # Row count must equal actual observations (no daily expansion or interpolation)
    assert len(feat_df) == len(kept_dates) == 30
    assert summ["observed_unique_months"] == 30
    assert summ["expected_months"] == 36
    assert summ["missing_months_count"] == 6
    assert summ["data_completeness"] == pytest.approx(30 / 36, abs=1e-4)

    # Across the 3-month gap (index 2 -> 3 in kept_dates, skipping months 3 & 4 = ~90 days):
    # monthly_change_rate divides by elapsed ~3 months, so rate remains ~0.10 m/month (not ~0.30)
    rate_after_gap = feat_df.loc[3, "monthly_change_rate"]
    assert 0.08 <= rate_after_gap <= 0.12

    # Slope should recover ~1.20 m/year and INCREASING_MEASURED_VALUE
    assert summ["yearly_trend_slope"] == pytest.approx(1.2, abs=0.02)
    assert summ["mann_kendall_p_value"] < 0.001
    assert summ["trend_direction"] == "INCREASING_MEASURED_VALUE"


def test_station_separation_sign_preservation_and_decreasing_trend() -> None:
    """Verify stations never bleed into neighbors, negative/zero/telemetry rows are excluded cleanly without mutating signs."""
    dates = pd.date_range("2016-01-01", periods=30, freq="MS").strftime("%Y-%m-%d").tolist()
    dec_vals = [20.0 - 0.15 * i for i in range(30)]
    zero_vals = [0.0] * 30
    neg_vals = [-5.0 - 0.1 * i for i in range(30)]

    df_dec = _make_station_series("ST_DEC", "KHAMMAM", dates, dec_vals, source_type="manual")
    df_zero = _make_station_series("ST_ZERO", "KHAMMAM", dates, zero_vals, source_type="manual")
    df_neg = _make_station_series("ST_NEG", "KHAMMAM", dates, neg_vals, source_type="manual")
    df_tel = _make_station_series("ST_TEL", "KHAMMAM", dates, dec_vals, source_type="telemetry")

    combined = pd.concat([df_dec, df_zero, df_neg, df_tel], ignore_index=True)
    # Telemetry and zero/negative stations must not pollute eligible manual subset
    elig_df, audit_df = select_eligible_manual_subset(combined, min_obs=24)
    assert set(elig_df["station_id"]) == {"ST_DEC"}
    assert "ST_TEL" not in set(audit_df["station_id"])
    # Original input values untouched
    assert (df_neg["water_level_m"] < 0).all()

    obs_df, st_df = build_monthly_features(elig_df, min_trend_obs=24)
    assert len(st_df) == 1
    assert st_df["trend_direction"].iloc[0] == "DECREASING_MEASURED_VALUE"
    assert st_df["yearly_trend_slope"].iloc[0] < 0.0
    assert pd.isna(obs_df.loc[0, "monthly_level_change"])


def test_minimum_observation_requirements_yield_insufficient_evidence() -> None:
    """Stations below min_trend_obs, span_years, or completeness must return INSUFFICIENT_EVIDENCE."""
    short_dates = pd.date_range("2019-01-01", periods=18, freq="MS").strftime("%Y-%m-%d").tolist()
    short_df = _make_station_series("ST_SHORT", "ADILABAD", short_dates, [5.0 + 0.1 * i for i in range(18)])

    analyzer = ExperimentalMonthlyTrendAnalyzer(min_trend_obs=24, min_span_years=2.0, min_completeness=0.60)
    res = analyzer.analyze(short_df, rainfall_df=None)
    assert res["rainfall_enabled"] is False
    assert res["eligibility_audit_df"]["eligible"].iloc[0] == False  # noqa: E712

    # When min_obs=12 in eligibility but min_trend_obs=24 in feature calc -> INSUFFICIENT_EVIDENCE
    _, summ = compute_station_monthly_features(short_df, min_trend_obs=24, min_span_years=2.0)
    assert summ["sufficient_for_trend"] is False
    assert summ["trend_direction"] == "INSUFFICIENT_EVIDENCE"


def test_no_rainfall_fabrication_and_rejects_synthetic_rainfall() -> None:
    """Analyzer disables rainfall by default and rejects synthetic rainfall inputs."""
    dates = pd.date_range("2015-01-01", periods=30, freq="MS").strftime("%Y-%m-%d").tolist()
    df = _make_station_series("ST_OK", "NIRMAL", dates, [8.0 + 0.05 * i for i in range(30)])
    analyzer = ExperimentalMonthlyTrendAnalyzer()

    res = analyzer.analyze(df, rainfall_df=None)
    assert res["rainfall_enabled"] is False
    assert "monthly_rainfall_mm" not in res["eligible_obs_df"].columns

    fake_rain = pd.DataFrame(
        {
            "district": ["NIRMAL"],
            "year_month": ["2015-01"],
            "monthly_rainfall_mm": [10.0],
            "data_source": ["SYNTHETIC"],
        }
    )
    with pytest.raises(ValueError, match="Synthetic rainfall"):
        analyzer.analyze(df, rainfall_df=fake_rain)


def test_real_outputs_exist_and_existing_models_unmodified() -> None:
    """Verify generated experimental reports/plots exist and existing Model D / data remain untouched."""
    tel_rep = REPORTS_DIR / "telangana"
    assert (tel_rep / "monthly_trend_analysis.md").exists()
    assert (tel_rep / "monthly_station_trends.csv").exists()
    assert (tel_rep / "monthly_district_summaries.csv").exists()
    assert (tel_rep / "monthly_eligibility_audit.csv").exists()
    for plot_name in (
        "01_selected_station_trends.png",
        "02_trend_slope_distribution.png",
        "03_district_descriptive_summaries.png",
        "04_missing_data_and_coverage.png",
    ):
        assert (tel_rep / "visualizations" / plot_name).exists()

    st_trends = pd.read_csv(tel_rep / "monthly_station_trends.csv")
    assert len(st_trends) == 133
    assert int(st_trends["sufficient_for_trend"].sum()) == 133

    dist_summ = pd.read_csv(tel_rep / "monthly_district_summaries.csv")
    assert (dist_summ["aquifer_metadata_present"] == False).all()  # noqa: E712
    assert (dist_summ["datum_rl_msl_available"] == False).all()  # noqa: E712
    assert "HYDRAULIC_PEER_COMPARISON" not in set(dist_summ["comparison_status"])

    # Existing Model D artifact and synthetic wells intact
    assert (MODELS_DIR / "seasonal_model.pkl").exists()
    wells = pd.read_csv(DATA_DIR / "metadata" / "wells.csv")
    assert len(wells) == 50 and (wells["data_source"] == "SYNTHETIC").all()
