"""Tests for Telangana zero, sign, matching, sampling, and reliability investigations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from src.real_telangana.clean_datasets import REAL_DATA_SOURCE
from src.real_telangana.investigate_quality import (
    classify_station_reliability,
    investigate_manual_zeros,
    investigate_matching_stations,
    investigate_telemetry_sampling,
    investigate_telemetry_signs,
)

ORIG_MANUAL = PROJECT_ROOT / "gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv"
ORIG_TELEMETRY = PROJECT_ROOT / "gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv"
RAW_MANUAL = DATA_DIR / "real_telangana" / "raw" / "gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv"
RAW_TELEMETRY = DATA_DIR / "real_telangana" / "raw" / "gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv"
CLEAN_MANUAL = DATA_DIR / "real_telangana" / "processed" / "telangana_manual_clean.csv"
CLEAN_TELEMETRY = DATA_DIR / "real_telangana" / "processed" / "telangana_telemetry_clean.csv"
TEL_REPORTS = REPORTS_DIR / "telangana"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_raw_and_cleaned_data_preserved_and_separate() -> None:
    """Original and cleaned CSVs preserve zeros, negative signs, and strict separation."""
    assert _sha256(ORIG_MANUAL) == _sha256(RAW_MANUAL)
    assert _sha256(ORIG_TELEMETRY) == _sha256(RAW_TELEMETRY)

    man = pd.read_csv(CLEAN_MANUAL, low_memory=False)
    tel = pd.read_csv(CLEAN_TELEMETRY, low_memory=False)

    # Zero and negative values preserved verbatim
    assert int((man["water_level_m"] == 0.0).sum()) == 72273
    assert int((man["water_level_m"] < 0.0).sum()) == 5
    assert int((tel["water_level_m"] < 0.0).sum()) == 2311
    assert int((tel["water_level_m"] == 0.0).sum()) == 1

    # Strict source separation
    assert (man["source_type"] == "manual").all() and (man["data_source"] == REAL_DATA_SOURCE).all()
    assert (tel["source_type"] == "telemetry").all() and (tel["data_source"] == REAL_DATA_SOURCE).all()


def test_investigation_functions_match_expected_findings() -> None:
    """Verify zero, sign, matching, sampling, and reliability functions produce exact consistent outputs."""
    man = pd.read_csv(CLEAN_MANUAL, low_memory=False)
    tel = pd.read_csv(CLEAN_TELEMETRY, low_memory=False)

    z_res = investigate_manual_zeros(man)
    assert z_res["summary"]["total_records"] == 153621
    assert z_res["summary"]["total_zero_records"] == 72273
    assert z_res["summary"]["all_zero_station_count"] == 6

    s_res = investigate_telemetry_signs(tel, RAW_TELEMETRY)
    assert s_res["metadata_documentation"]["measurement_reference_documented"] is False
    st_signs = s_res["station_sign_table"]
    assert len(st_signs) == 16
    assert int((st_signs["sign_category"] == "negative_only").sum()) == 8
    assert int((st_signs["sign_category"] == "positive_or_zero_only").sum()) == 6
    assert int((st_signs["sign_category"] == "mixed_sign").sum()) == 1
    assert int((st_signs["sign_category"] == "all_zero").sum()) == 1
    row_1155 = st_signs[st_signs["station_id"] == "TSGWD_1155"].iloc[0]
    assert int(row_1155["sign_changes"]) == 1 and float(row_1155["min_m"]) < 0 < float(row_1155["max_m"])

    match_df = investigate_matching_stations(man, tel)
    assert len(match_df) == 16
    assert match_df["district_match"].all()
    assert (match_df["coord_distance_km"] == 0.0).all()
    assert (match_df["shared_months_count"] == 0).all()

    samp_res = investigate_telemetry_sampling(tel)
    samp_st = samp_res["station_sampling_table"]
    assert int((~samp_st["has_gte_24_obs"]).sum()) == 5
    assert int((~samp_st["sufficient_span_for_trend"]).sum()) == 5
    assert samp_res["regime_counts_overall"]["regular_6_hourly (5.75h-6.25h)"] == 3746
    assert samp_res["regime_counts_overall"]["commissioning_or_sub_hourly (<1h)"] == 76

    man_rel, tel_rel = classify_station_reliability(z_res["station_table"], st_signs, samp_st)
    assert len(man_rel) == 1024 and len(tel_rel) == 16
    assert set(tel_rel["quality_category"]).issubset(
        {"Suitable for analysis", "Suitable with caution", "Insufficient data", "Measurement convention unverified"}
    )


def test_investigation_reports_generated_and_clean() -> None:
    """Verify station_reliability_report.md, model_d_readiness_assessment.md, and CSVs exist."""
    rel_md = TEL_REPORTS / "station_reliability_report.md"
    mod_d_md = TEL_REPORTS / "model_d_readiness_assessment.md"
    assert rel_md.exists() and mod_d_md.exists()

    txt = rel_md.read_text(encoding="utf-8")
    assert "TSGWD_1155" in txt
    assert "Suitable for analysis" in txt
    assert "Suitable with caution" in txt
    assert "Insufficient data" in txt
    assert "Measurement convention unverified" in txt
    assert "2466.2d < 30d" not in txt

    inv = json.loads((TEL_REPORTS / "investigation_summary.json").read_text(encoding="utf-8"))
    assert inv["reliability_category_counts"]["manual"]["Suitable for analysis"] == 133
