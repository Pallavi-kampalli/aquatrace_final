"""Tests for real Telangana groundwater profiling, cleaning, feature prep, and isolation from synthetic data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from src.real_telangana.clean_datasets import (
    REAL_DATA_SOURCE,
    STANDARD_COLUMNS,
    clean_telangana_dataset,
)
from src.real_telangana.feature_prep import (
    ALLOWED_TELANGANA_FEATURES,
    prepare_telangana_groundwater_features,
)

RAW_ORIG_MANUAL = PROJECT_ROOT / "gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv"
RAW_ORIG_TELEMETRY = PROJECT_ROOT / "gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv"
COPY_RAW_MANUAL = DATA_DIR / "real_telangana" / "raw" / "gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv"
COPY_RAW_TELEMETRY = DATA_DIR / "real_telangana" / "raw" / "gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv"
CLEAN_MANUAL = DATA_DIR / "real_telangana" / "processed" / "telangana_manual_clean.csv"
CLEAN_TELEMETRY = DATA_DIR / "real_telangana" / "processed" / "telangana_telemetry_clean.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_original_csv_files_unchanged_and_copied_cleanly() -> None:
    """Verify original root CSVs are intact and byte-identical to organized raw copies."""
    assert RAW_ORIG_MANUAL.exists() and COPY_RAW_MANUAL.exists()
    assert RAW_ORIG_TELEMETRY.exists() and COPY_RAW_TELEMETRY.exists()
    assert _sha256(RAW_ORIG_MANUAL) == _sha256(COPY_RAW_MANUAL)
    assert _sha256(RAW_ORIG_TELEMETRY) == _sha256(COPY_RAW_TELEMETRY)


def test_cleaned_datasets_schema_timestamps_stations_and_separation() -> None:
    """Verify cleaned manual and telemetry CSVs match schema, preserve IDs, parse dates, and stay separated."""
    raw_m = pd.read_csv(COPY_RAW_MANUAL, usecols=["Station", "Latitude", "Groundwater Level Quarterly Manual (meter)"], low_memory=False)
    raw_t = pd.read_csv(COPY_RAW_TELEMETRY, usecols=["Station", "Groundwater Level Telemetry Quadridaily (meter)"], low_memory=False)

    clean_m = pd.read_csv(CLEAN_MANUAL, low_memory=False)
    clean_t = pd.read_csv(CLEAN_TELEMETRY, low_memory=False)

    # Exact standardized columns
    assert list(clean_m.columns) == STANDARD_COLUMNS
    assert list(clean_t.columns) == STANDARD_COLUMNS

    # Timestamps parse cleanly
    assert pd.to_datetime(clean_m["timestamp"], format="ISO8601", errors="coerce").notna().all()
    assert pd.to_datetime(clean_t["timestamp"], format="ISO8601", errors="coerce").notna().all()

    # Station IDs preserved verbatim
    assert set(clean_m["station_id"].astype(str)) == set(raw_m["Station"].astype(str))
    assert set(clean_t["station_id"].astype(str)) == set(raw_t["Station"].astype(str))
    assert clean_m["station_id"].nunique() == 1024
    assert clean_t["station_id"].nunique() == 16

    # Missing coordinates preserved as NaN (not invented) and '-' placeholders converted to NaN
    assert int(clean_m["latitude"].isna().sum()) == int(raw_m["Latitude"].isna().sum()) == 869
    assert not (clean_m["block"].dropna().astype(str) == "-").any()
    assert not (clean_m["village"].dropna().astype(str) == "-").any()

    # Original groundwater sign conventions preserved (no abs() or negation)
    assert (clean_t["water_level_m"] < 0).sum() == (raw_t["Groundwater Level Telemetry Quadridaily (meter)"] < 0).sum() == 2311
    assert (clean_m["water_level_m"] == 0).sum() == (raw_m["Groundwater Level Quarterly Manual (meter)"] == 0).sum() == 72273

    # Source separation & zero mixing with synthetic data
    assert (clean_m["source_type"] == "manual").all()
    assert (clean_t["source_type"] == "telemetry").all()
    assert (clean_m["data_source"] == REAL_DATA_SOURCE).all()
    assert (clean_t["data_source"] == REAL_DATA_SOURCE).all()
    assert "SYNTHETIC" not in set(clean_m["data_source"])
    assert "SYNTHETIC" not in set(clean_t["data_source"])
    assert not clean_m["station_id"].str.startswith("AQW-").any()
    assert not clean_t["station_id"].str.startswith("AQW-").any()


def test_duplicate_detection_and_cleaning_execution(tmp_path: Path) -> None:
    """Verify clean_telangana_dataset detects/documents duplicates and preserves sign conventions."""
    sample_csv = tmp_path / "sample_gwl.csv"
    pd.DataFrame(
        [
            {
                "SlNo": 1,
                "Station": "TSGWD_TEST",
                "Agency": "Telangana GW",
                "State LGD Code": 36,
                "State": "Telangana",
                "District LGD Code": 501,
                "District": "ADILABAD",
                "Tehsil": "ADILABAD",
                "Block": "-",
                "Village": "-",
                "Latitude": np.nan,
                "Longitude": np.nan,
                "Data Acquisition Time": "01-05-2019 00:00",
                "Groundwater Level Telemetry Quadridaily (meter)": -12.4,
            },
            {
                "SlNo": 2,
                "Station": "TSGWD_TEST",
                "Agency": "Telangana GW",
                "State LGD Code": 36,
                "State": "Telangana",
                "District LGD Code": 501,
                "District": "ADILABAD",
                "Tehsil": "ADILABAD",
                "Block": "-",
                "Village": "-",
                "Latitude": np.nan,
                "Longitude": np.nan,
                "Data Acquisition Time": "01-05-2019 00:00",
                "Groundwater Level Telemetry Quadridaily (meter)": -12.4,
            },
        ]
    ).to_csv(sample_csv, index=False)

    cleaned, summary = clean_telangana_dataset(
        raw_csv_path=sample_csv,
        wl_col="Groundwater Level Telemetry Quadridaily (meter)",
        source_type="telemetry",
        source_frequency="telemetry_6_hourly",
    )
    assert summary["exact_row_duplicates_detected"] == 1
    assert summary["rows_removed_as_exact_duplicates"] == 1
    assert len(cleaned) == 1
    assert cleaned["water_level_m"].iloc[0] == -12.4
    assert pd.isna(cleaned["block"].iloc[0])
    assert pd.isna(cleaned["latitude"].iloc[0])


def test_synthetic_datasets_untouched_and_reports_exist() -> None:
    """Verify synthetic wells remain untouched and Telangana profiling/cleaning reports exist."""
    wells = pd.read_csv(DATA_DIR / "metadata" / "wells.csv")
    assert len(wells) == 50
    assert (wells["data_source"] == "SYNTHETIC").all()

    clean_summary = json.loads((DATA_DIR / "real_telangana" / "processed" / "cleaning_summary.json").read_text(encoding="utf-8"))
    assert clean_summary["manual"]["outliers_removed"] == 0
    assert clean_summary["telemetry"]["outliers_removed"] == 0

    assert (REPORTS_DIR / "telangana" / "profiling_summary.json").exists()
    assert (REPORTS_DIR / "telangana" / "telangana_data_quality_report.md").exists()
    assert (REPORTS_DIR / "telangana" / "telangana_model_integration_assessment.md").exists()


def test_telangana_feature_prep_safe_columns_only() -> None:
    """Verify future feature prep computes only allowed groundwater features and no pump fields."""
    clean_t = pd.read_csv(CLEAN_TELEMETRY, low_memory=False)
    sub = clean_t[clean_t["station_id"].isin(["TSGWD_1189", "TSGWD_1457"])].copy()
    feat_df, trend_df = prepare_telangana_groundwater_features(sub, rolling_window=4, min_trend_obs=12)

    for col in ALLOWED_TELANGANA_FEATURES:
        assert col in feat_df.columns
    for forbidden in ("pump_current", "pump_voltage", "pump_runtime", "registered_flow", "registered_volume", "drawdown_m"):
        assert forbidden not in feat_df.columns

    # TSGWD_1457 has 1 observation -> insufficient for trend
    row_1457 = trend_df[trend_df["station_id"] == "TSGWD_1457"].iloc[0]
    assert bool(row_1457["sufficient_for_trend"]) is False
    assert pd.isna(row_1457["yearly_groundwater_trend"])
