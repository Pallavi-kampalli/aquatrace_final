"""Standardized cleaning script for real Telangana groundwater datasets.

Standardizes both manual and telemetry datasets separately into a common
14-column schema without merging sampling frequencies, inventing coordinates,
interpolating missing readings, altering sign conventions, or silently dropping
outliers.

Usage:
    python -m src.real_telangana.clean_datasets
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.real_telangana.profile_datasets import DATASET_SPECS

TELANGANA_RAW_DIR = DATA_DIR / "real_telangana" / "raw"
TELANGANA_PROCESSED_DIR = DATA_DIR / "real_telangana" / "processed"
REAL_DATA_SOURCE = "REAL_TELANGANA_GWD"

STANDARD_COLUMNS = [
    "station_id",
    "agency",
    "state",
    "district",
    "tehsil",
    "block",
    "village",
    "latitude",
    "longitude",
    "timestamp",
    "water_level_m",
    "source_type",
    "source_frequency",
    "data_source",
]


def _clean_text_col(series: pd.Series) -> pd.Series:
    """Trim whitespace and convert placeholder '-' or empty strings transparently to NaN."""
    s = series.astype("string").str.strip()
    return s.replace({"-": pd.NA, "": pd.NA, "nan": pd.NA, "None": pd.NA})


def clean_telangana_dataset(
    raw_csv_path: Path,
    wl_col: str,
    source_type: str,
    source_frequency: str,
) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Clean one Telangana CSV into STANDARD_COLUMNS without modifying raw values or sign."""
    raw_df = pd.read_csv(raw_csv_path, low_memory=False)
    if wl_col not in raw_df.columns:
        raise KeyError(f"Column '{wl_col}' not found in {raw_csv_path.name}")

    # Parse timestamps (DD-MM-YYYY HH:MM)
    ts_parsed = pd.to_datetime(raw_df["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
    invalid_ts_count = int(ts_parsed.isna().sum())

    # Convert water level strictly to numeric without changing values or sign conventions
    wl_numeric = pd.to_numeric(raw_df[wl_col], errors="coerce")
    non_numeric_wl_count = int((raw_df[wl_col].notna() & wl_numeric.isna()).sum())

    # Coordinates preserved as-is (do not invent missing lat/lon)
    lat = pd.to_numeric(raw_df["Latitude"], errors="coerce")
    lon = pd.to_numeric(raw_df["Longitude"], errors="coerce")

    clean_df = pd.DataFrame(
        {
            "station_id": raw_df["Station"].astype("string").str.strip(),
            "agency": _clean_text_col(raw_df["Agency"]),
            "state": _clean_text_col(raw_df["State"]),
            "district": _clean_text_col(raw_df["District"]),
            "tehsil": _clean_text_col(raw_df["Tehsil"]),
            "block": _clean_text_col(raw_df["Block"]),
            "village": _clean_text_col(raw_df["Village"]),
            "latitude": lat,
            "longitude": lon,
            "timestamp": ts_parsed.dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "water_level_m": wl_numeric,
            "source_type": source_type,
            "source_frequency": source_frequency,
            "data_source": REAL_DATA_SOURCE,
        }
    )

    # Identify duplicates BEFORE deciding how to handle them
    exact_row_dups = int(clean_df.duplicated().sum())
    station_ts_dups = int(clean_df.duplicated(subset=["station_id", "timestamp"]).sum())

    # Only drop exact full-row duplicates if any exist; preserve all non-duplicate rows and outliers
    if exact_row_dups > 0:
        clean_df = clean_df.drop_duplicates().reset_index(drop=True)

    # Sort deterministically by station_id and chronological timestamp
    clean_df = clean_df.sort_values(["station_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    clean_df = clean_df[STANDARD_COLUMNS]

    summary = {
        "raw_file": raw_csv_path.name,
        "input_rows": int(len(raw_df)),
        "output_rows": int(len(clean_df)),
        "unique_stations": int(clean_df["station_id"].nunique()),
        "invalid_timestamps": invalid_ts_count,
        "non_numeric_water_levels": non_numeric_wl_count,
        "exact_row_duplicates_detected": exact_row_dups,
        "station_timestamp_duplicates_detected": station_ts_dups,
        "rows_removed_as_exact_duplicates": int(len(raw_df) - len(clean_df)),
        "outliers_removed": 0,
        "missing_counts": {col: int(clean_df[col].isna().sum()) for col in STANDARD_COLUMNS},
        "data_source": REAL_DATA_SOURCE,
    }
    return clean_df, summary


def run_cleaning(save_outputs: bool = True) -> Dict[str, object]:
    """Clean both manual and telemetry Telangana datasets separately and save outputs."""
    TELANGANA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    manual_clean, manual_summary = clean_telangana_dataset(
        raw_csv_path=TELANGANA_RAW_DIR / DATASET_SPECS["manual"]["filename"],
        wl_col=DATASET_SPECS["manual"]["wl_col"],
        source_type="manual",
        source_frequency="manual_quarterly_labelled",
    )
    telemetry_clean, telemetry_summary = clean_telangana_dataset(
        raw_csv_path=TELANGANA_RAW_DIR / DATASET_SPECS["telemetry"]["filename"],
        wl_col=DATASET_SPECS["telemetry"]["wl_col"],
        source_type="telemetry",
        source_frequency="telemetry_6_hourly",
    )

    if save_outputs:
        manual_clean.to_csv(TELANGANA_PROCESSED_DIR / "telangana_manual_clean.csv", index=False)
        telemetry_clean.to_csv(TELANGANA_PROCESSED_DIR / "telangana_telemetry_clean.csv", index=False)
        payload = {"manual": manual_summary, "telemetry": telemetry_summary}
        (TELANGANA_PROCESSED_DIR / "cleaning_summary.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    return {"manual": manual_summary, "telemetry": telemetry_summary}


if __name__ == "__main__":
    res = run_cleaning(save_outputs=True)
    print(json.dumps(res, indent=2))
