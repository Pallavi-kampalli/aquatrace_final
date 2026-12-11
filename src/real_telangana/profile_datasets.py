"""Reusable profiler for real Telangana groundwater CSV datasets.

Usage:
    python -m src.real_telangana.profile_datasets
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import DATA_DIR, REPORTS_DIR

TELANGANA_RAW_DIR = DATA_DIR / "real_telangana" / "raw"
TELANGANA_REPORTS_DIR = REPORTS_DIR / "telangana"

DATASET_SPECS = {
    "manual": {
        "filename": "gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv",
        "wl_col": "Groundwater Level Quarterly Manual (meter)",
        "labelled_frequency": "quarterly",
        "min_sufficient_obs": 12,
    },
    "telemetry": {
        "filename": "gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv",
        "wl_col": "Groundwater Level Telemetry Quadridaily (meter)",
        "labelled_frequency": "6-hourly",
        "min_sufficient_obs": 24,
    },
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _bucket_interval_hours(h: float) -> str:
    if h == 0.0:
        return "0h (duplicate_timestamp)"
    if h < 1.0:
        return "<1h (sub_hourly)"
    if abs(h - 6.0) <= 0.25:
        return "6h (nominal_6_hourly)"
    if 1.0 <= h < 23.0:
        return "1h_to_23h"
    if 23.0 <= h <= 25.0:
        return "~1d (daily)"
    if 25.0 < h < 24.0 * 25.0:
        return "2d_to_24d"
    if 24.0 * 25.0 <= h <= 24.0 * 35.0:
        return "25d_to_35d (~monthly)"
    if 24.0 * 35.0 < h < 24.0 * 75.0:
        return "36d_to_74d"
    if 24.0 * 75.0 <= h <= 24.0 * 110.0:
        return "75d_to_110d (~quarterly)"
    return ">110d (multi_quarter_or_gap)"


def profile_single_dataset(csv_path: Path, wl_col: str, min_sufficient_obs: int) -> Dict[str, object]:
    """Profile one Telangana groundwater CSV using its actual column names."""
    df = pd.read_csv(csv_path, low_memory=False)
    if wl_col not in df.columns:
        raise KeyError(f"Expected groundwater column '{wl_col}' not found in {csv_path.name}: {list(df.columns)}")

    ts = pd.to_datetime(df["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
    invalid_ts = int(ts.isna().sum())
    wl = pd.to_numeric(df[wl_col], errors="coerce")
    non_numeric_wl = int((df[wl_col].notna() & wl.isna()).sum())

    # Null and placeholder '-' inspection
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    dash_per_col = {col: int((df[col].astype(str).str.strip() == "-").sum()) for col in df.columns if df[col].dtype == object or str(df[col].dtype) == "str"}

    # Duplicate checks
    full_dups = int(df.duplicated().sum())
    cols_no_slno = [c for c in df.columns if c != "SlNo"]
    content_dups = int(df.duplicated(subset=cols_no_slno).sum())
    station_ts_dups = int(df.assign(_ts=ts).duplicated(subset=["Station", "_ts"]).sum())

    # Station & district & coordinate coverage
    stations = df["Station"].astype(str)
    districts = df["District"].astype(str)
    lat = pd.to_numeric(df["Latitude"], errors="coerce")
    lon = pd.to_numeric(df["Longitude"], errors="coerce")
    both_coords = lat.notna() & lon.notna()

    # Observation intervals per station
    work = pd.DataFrame({"Station": stations, "ts": ts, "wl": wl}).dropna(subset=["ts"])
    work = work.sort_values(["Station", "ts"]).reset_index(drop=True)
    work["dt_hours"] = work.groupby("Station", sort=False)["ts"].diff().dt.total_seconds() / 3600.0
    dt_pos = work["dt_hours"].dropna()

    per_station_counts = work.groupby("Station").size()
    insufficient_stations = sorted(per_station_counts[per_station_counts < min_sufficient_obs].index.tolist())

    per_station_med_days = work.groupby("Station")["dt_hours"].median().dropna() / 24.0
    interval_buckets = dt_pos.map(_bucket_interval_hours).value_counts().to_dict()

    # Sign conventions & zero/outlier diagnostics
    wl_valid = wl.dropna()
    q1, q3 = float(wl_valid.quantile(0.25)), float(wl_valid.quantile(0.75))
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    iqr_outliers = int(((wl_valid < low_fence) | (wl_valid > high_fence)).sum())

    # Station-level sign mix (all >=0 vs all <0 vs mixed)
    st_signs = work.dropna(subset=["wl"]).groupby("Station")["wl"].agg(
        has_neg=lambda s: bool((s < 0).any()),
        has_pos=lambda s: bool((s > 0).any()),
        all_zero=lambda s: bool((s == 0).all()),
    )
    sign_summary = {
        "positive_only_or_zero_stations": int((~st_signs["has_neg"] & st_signs["has_pos"]).sum()),
        "negative_only_stations": int((st_signs["has_neg"] & ~st_signs["has_pos"]).sum()),
        "mixed_sign_stations": int((st_signs["has_neg"] & st_signs["has_pos"]).sum()),
        "all_zero_stations": int(st_signs["all_zero"].sum()),
    }

    # Consecutive jump check (> 10 m between consecutive readings of same station)
    work["dwl_abs"] = work.groupby("Station", sort=False)["wl"].diff().abs()
    large_jumps_gt_10m = int((work["dwl_abs"] > 10.0).sum())

    return {
        "file": csv_path.name,
        "rows": int(len(df)),
        "columns_count": int(df.shape[1]),
        "columns": list(df.columns),
        "groundwater_column": wl_col,
        "unique_stations": int(stations.nunique()),
        "unique_districts": int(districts.nunique()),
        "districts": sorted(districts.unique().tolist()),
        "agencies": sorted(df["Agency"].astype(str).unique().tolist()),
        "coordinates": {
            "rows_with_valid_lat_lon": int(both_coords.sum()),
            "rows_missing_lat_lon": int((~both_coords).sum()),
            "stations_with_valid_coords": int(df.loc[both_coords, "Station"].nunique()),
            "stations_missing_coords": int(df.loc[~both_coords, "Station"].nunique()),
            "lat_min": round(float(lat.min()), 6) if lat.notna().any() else None,
            "lat_max": round(float(lat.max()), 6) if lat.notna().any() else None,
            "lon_min": round(float(lon.min()), 6) if lon.notna().any() else None,
            "lon_max": round(float(lon.max()), 6) if lon.notna().any() else None,
        },
        "missing_values_per_column": missing_per_col,
        "dash_placeholders_per_column": dash_per_col,
        "duplicates": {
            "exact_full_row_duplicates": full_dups,
            "content_duplicates_excluding_slno": content_dups,
            "duplicate_station_timestamp_pairs": station_ts_dups,
        },
        "timestamps": {
            "min_timestamp": ts.min().isoformat() if ts.notna().any() else None,
            "max_timestamp": ts.max().isoformat() if ts.notna().any() else None,
            "invalid_or_missing_timestamps": invalid_ts,
        },
        "water_level_stats": {
            "non_null_count": int(wl_valid.count()),
            "non_numeric_values": non_numeric_wl,
            "min_m": round(float(wl_valid.min()), 4),
            "q25_m": round(q1, 4),
            "median_m": round(float(wl_valid.median()), 4),
            "mean_m": round(float(wl_valid.mean()), 4),
            "q75_m": round(q3, 4),
            "max_m": round(float(wl_valid.max()), 4),
            "std_m": round(float(wl_valid.std(ddof=1)), 4),
            "negative_count": int((wl_valid < 0).sum()),
            "exact_zero_count": int((wl_valid == 0).sum()),
            "positive_count": int((wl_valid > 0).sum()),
            "iqr_outlier_fences_m": [round(low_fence, 3), round(high_fence, 3)],
            "iqr_outlier_count": iqr_outliers,
            "large_consecutive_jumps_gt_10m": large_jumps_gt_10m,
            "station_sign_conventions": sign_summary,
        },
        "sampling_intervals": {
            "total_intervals": int(len(dt_pos)),
            "min_hours": round(float(dt_pos.min()), 4),
            "p25_hours": round(float(dt_pos.quantile(0.25)), 4),
            "median_hours": round(float(dt_pos.median()), 4),
            "p75_hours": round(float(dt_pos.quantile(0.75)), 4),
            "max_hours": round(float(dt_pos.max()), 2),
            "median_days_across_stations": {
                "min": round(float(per_station_med_days.min()), 2),
                "median": round(float(per_station_med_days.median()), 2),
                "max": round(float(per_station_med_days.max()), 2),
            },
            "interval_bucket_counts": interval_buckets,
        },
        "station_sufficiency": {
            "min_obs_threshold": min_sufficient_obs,
            "obs_per_station_min": int(per_station_counts.min()),
            "obs_per_station_median": float(per_station_counts.median()),
            "obs_per_station_max": int(per_station_counts.max()),
            "insufficient_station_count": len(insufficient_stations),
            "insufficient_stations_sample": insufficient_stations[:15],
        },
    }


def check_cross_dataset_station_overlap(manual_path: Path, telemetry_path: Path) -> Dict[str, object]:
    """Compare Station IDs and geographic proximity between manual and telemetry stations."""
    m_df = pd.read_csv(manual_path, usecols=["Station", "District", "Latitude", "Longitude"], low_memory=False)
    t_df = pd.read_csv(telemetry_path, usecols=["Station", "District", "Latitude", "Longitude"], low_memory=False)

    m_st = m_df.drop_duplicates(subset=["Station"]).copy()
    t_st = t_df.drop_duplicates(subset=["Station"]).copy()

    shared_ids = sorted(set(m_st["Station"].astype(str)) & set(t_st["Station"].astype(str)))

    m_valid = m_st.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)
    t_valid = t_st.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)

    proximity_pairs = []
    for _, trow in t_valid.iterrows():
        tlat, tlon = float(trow["Latitude"]), float(trow["Longitude"])
        best_dist = float("inf")
        best_m_id = None
        best_m_dist_name = None
        for _, mrow in m_valid.iterrows():
            d = _haversine_km(tlat, tlon, float(mrow["Latitude"]), float(mrow["Longitude"]))
            if d < best_dist:
                best_dist = d
                best_m_id = str(mrow["Station"])
                best_m_dist_name = str(mrow["District"])
        proximity_pairs.append(
            {
                "telemetry_station": str(trow["Station"]),
                "telemetry_district": str(trow["District"]),
                "nearest_manual_station": best_m_id,
                "nearest_manual_district": best_m_dist_name,
                "distance_km": round(best_dist, 3),
            }
        )

    return {
        "shared_station_ids": shared_ids,
        "shared_station_id_count": len(shared_ids),
        "nearest_manual_per_telemetry_station": proximity_pairs,
    }


def run_profiling(save_json: bool = True) -> Dict[str, object]:
    """Profile both Telangana raw CSV datasets and save JSON summary."""
    manual_path = TELANGANA_RAW_DIR / DATASET_SPECS["manual"]["filename"]
    telemetry_path = TELANGANA_RAW_DIR / DATASET_SPECS["telemetry"]["filename"]

    results = {
        "manual": profile_single_dataset(
            manual_path,
            wl_col=DATASET_SPECS["manual"]["wl_col"],
            min_sufficient_obs=DATASET_SPECS["manual"]["min_sufficient_obs"],
        ),
        "telemetry": profile_single_dataset(
            telemetry_path,
            wl_col=DATASET_SPECS["telemetry"]["wl_col"],
            min_sufficient_obs=DATASET_SPECS["telemetry"]["min_sufficient_obs"],
        ),
        "cross_dataset_comparison": check_cross_dataset_station_overlap(manual_path, telemetry_path),
    }

    if save_json:
        TELANGANA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TELANGANA_REPORTS_DIR / "profiling_summary.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_profiling(save_json=True)
    print(json.dumps(res, indent=2))
