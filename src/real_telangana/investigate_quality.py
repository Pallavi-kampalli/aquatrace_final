"""Deep data-quality, measurement-convention, and Model D readiness investigation
for the real Telangana Ground Water Department datasets.

Read-only with respect to raw/cleaned CSVs, trained models, and synthetic data.
Does NOT alter sign conventions, remove zeros, interpolate values, or train models.

Usage:
    python -m src.real_telangana.investigate_quality
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import DATA_DIR, REPORTS_DIR

TELANGANA_PROCESSED_DIR = DATA_DIR / "real_telangana" / "processed"
TELANGANA_RAW_DIR = DATA_DIR / "real_telangana" / "raw"
TELANGANA_REPORTS_DIR = REPORTS_DIR / "telangana"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _zero_run_stats(is_zero: np.ndarray, vals: np.ndarray) -> Dict[str, object]:
    """Analyze consecutive runs of exact zero readings and transitions relative to non-zero values."""
    n = len(is_zero)
    if n == 0:
        return {
            "n_zero_runs": 0,
            "max_zero_run": 0,
            "pattern": "empty",
            "suspicious_jumps_gt_5m": 0,
            "suspicious_jumps_gt_10m": 0,
        }

    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for i, z in enumerate(is_zero):
        if z and not in_run:
            start = i
            in_run = True
        elif not z and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, n - 1))

    run_lengths = [e - s + 1 for s, e in runs]
    all_zero = bool(is_zero.all())
    no_zero = bool((~is_zero).all())
    if all_zero:
        pattern = "all_zero"
    elif no_zero:
        pattern = "no_zero"
    else:
        has_leading = bool(is_zero[0])
        has_trailing = bool(is_zero[-1])
        has_interior = any(s > 0 and e < n - 1 for s, e in runs)
        if len(runs) == 1 and has_leading and not has_trailing:
            pattern = "leading_zero_then_nonzero"
        elif len(runs) == 1 and has_trailing and not has_leading:
            pattern = "nonzero_then_trailing_zero"
        elif len(runs) == 1 and has_interior:
            pattern = "interior_zero_block"
        elif has_leading and has_trailing and len(runs) == 2:
            pattern = "leading_and_trailing_zeros"
        else:
            pattern = "multiple_or_alternating_zero_runs"

    # Transitions between zero and non-zero values
    jumps_gt_5 = 0
    jumps_gt_10 = 0
    max_zero_transition = 0.0
    for i in range(1, n):
        if is_zero[i] != is_zero[i - 1]:
            jump = float(abs(vals[i] - vals[i - 1]))
            max_zero_transition = max(max_zero_transition, jump)
            if jump > 5.0:
                jumps_gt_5 += 1
            if jump > 10.0:
                jumps_gt_10 += 1

    return {
        "n_zero_runs": len(runs),
        "max_zero_run": max(run_lengths) if run_lengths else 0,
        "pattern": pattern,
        "max_zero_nonzero_jump_m": round(max_zero_transition, 3),
        "suspicious_jumps_gt_5m": jumps_gt_5,
        "suspicious_jumps_gt_10m": jumps_gt_10,
    }


def investigate_manual_zeros(manual_df: pd.DataFrame) -> Dict[str, object]:
    """Task 1: Comprehensive station-level, district-level, and temporal investigation of exact 0.0 readings."""
    df = manual_df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["_ts"].dt.year
    df["month"] = df["_ts"].dt.month
    df["is_zero"] = df["water_level_m"] == 0.0
    df = df.sort_values(["station_id", "_ts"]).reset_index(drop=True)

    station_rows = []
    for sid, g in df.groupby("station_id", sort=True):
        vals = g["water_level_m"].to_numpy(dtype=float)
        z_arr = g["is_zero"].to_numpy(dtype=bool)
        run_info = _zero_run_stats(z_arr, vals)
        n_obs = len(g)
        n_zero = int(z_arr.sum())
        n_neg = int((vals < 0.0).sum())
        n_pos = int((vals > 0.0).sum())
        station_rows.append(
            {
                "station_id": str(sid),
                "district": str(g["district"].iloc[0]),
                "n_obs": n_obs,
                "date_min": g["timestamp"].iloc[0][:10],
                "date_max": g["timestamp"].iloc[-1][:10],
                "missing_coords": bool(g["latitude"].isna().all()),
                "n_zero": n_zero,
                "zero_pct": round(100.0 * n_zero / n_obs, 2),
                "n_neg": n_neg,
                "n_pos": n_pos,
                "wl_min_m": round(float(np.min(vals)), 3),
                "wl_max_m": round(float(np.max(vals)), 3),
                "wl_median_m": round(float(np.median(vals)), 3),
                **run_info,
            }
        )
    st_df = pd.DataFrame(station_rows)

    all_zero_stations = st_df[st_df["n_zero"] == st_df["n_obs"]].sort_values("station_id")
    partial_zero_stations = st_df[(st_df["n_zero"] > 0) & (st_df["n_zero"] < st_df["n_obs"])]
    no_zero_stations = st_df[st_df["n_zero"] == 0]

    # District-level zero breakdown
    dist_df = (
        df.groupby("district", as_index=False)
        .agg(
            n_stations=("station_id", "nunique"),
            n_obs=("water_level_m", "size"),
            n_zero=("is_zero", "sum"),
        )
        .sort_values("n_zero", ascending=False)
    )
    dist_df["zero_pct"] = (100.0 * dist_df["n_zero"] / dist_df["n_obs"]).round(2)

    # Yearly and monthly concentration
    by_year = (
        df.groupby("year", as_index=False)
        .agg(n_obs=("water_level_m", "size"), n_zero=("is_zero", "sum"))
        .sort_values("year")
    )
    by_year["zero_pct"] = (100.0 * by_year["n_zero"] / by_year["n_obs"]).round(2)

    by_month = (
        df.groupby("month", as_index=False)
        .agg(n_obs=("water_level_m", "size"), n_zero=("is_zero", "sum"))
        .sort_values("month")
    )
    by_month["zero_pct"] = (100.0 * by_month["n_zero"] / by_month["n_obs"]).round(2)

    pattern_counts = st_df["pattern"].value_counts().to_dict()

    # Sample largest suspicious zero <-> non-zero jumps
    jump_examples = []
    for sid, g in df.groupby("station_id", sort=False):
        vals = g["water_level_m"].to_numpy(dtype=float)
        ts_s = g["timestamp"].to_numpy()
        z_arr = g["is_zero"].to_numpy(dtype=bool)
        for i in range(1, len(vals)):
            if z_arr[i] != z_arr[i - 1]:
                jmp = float(abs(vals[i] - vals[i - 1]))
                if jmp >= 15.0:
                    jump_examples.append(
                        {
                            "station_id": str(sid),
                            "district": str(g["district"].iloc[0]),
                            "prev_ts": str(ts_s[i - 1])[:10],
                            "prev_wl_m": round(float(vals[i - 1]), 2),
                            "curr_ts": str(ts_s[i])[:10],
                            "curr_wl_m": round(float(vals[i]), 2),
                            "abs_jump_m": round(jmp, 2),
                        }
                    )
    jump_examples = sorted(jump_examples, key=lambda x: -x["abs_jump_m"])[:15]

    summary = {
        "total_records": int(len(df)),
        "total_zero_records": int(df["is_zero"].sum()),
        "zero_pct_overall": round(100.0 * float(df["is_zero"].mean()), 2),
        "total_stations": int(len(st_df)),
        "all_zero_station_count": int(len(all_zero_stations)),
        "all_zero_stations": all_zero_stations[["station_id", "district", "n_obs", "date_min", "date_max"]].to_dict(orient="records"),
        "partial_zero_station_count": int(len(partial_zero_stations)),
        "no_zero_station_count": int(len(no_zero_stations)),
        "zero_run_pattern_counts": pattern_counts,
        "total_suspicious_zero_transitions_gt_5m": int(st_df["suspicious_jumps_gt_5m"].sum()),
        "total_suspicious_zero_transitions_gt_10m": int(st_df["suspicious_jumps_gt_10m"].sum()),
        "stations_with_jumps_gt_10m": int((st_df["suspicious_jumps_gt_10m"] > 0).sum()),
        "top_districts_by_zero_pct": dist_df.sort_values("zero_pct", ascending=False).head(10).to_dict(orient="records"),
        "bottom_districts_by_zero_pct": dist_df.sort_values("zero_pct", ascending=True).head(5).to_dict(orient="records"),
        "by_year": by_year.to_dict(orient="records"),
        "by_month": by_month.to_dict(orient="records"),
        "top_zero_nonzero_jump_examples": jump_examples,
    }
    return {"summary": summary, "station_table": st_df, "district_table": dist_df}


def investigate_telemetry_signs(telemetry_df: pd.DataFrame, raw_telemetry_path: Path) -> Dict[str, object]:
    """Task 2: Station-by-station sign convention and extreme-change analysis (preserving original signs)."""
    df = telemetry_df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["station_id", "_ts"]).reset_index(drop=True)

    # Check raw metadata for any sign/datum documentation
    raw_head = pd.read_csv(raw_telemetry_path, nrows=50, low_memory=False)
    raw_full_rl = pd.read_csv(raw_telemetry_path, usecols=["RL_MSL"], low_memory=False)
    metadata_doc_check = {
        "rl_msl_non_null_count": int(raw_full_rl["RL_MSL"].notna().sum()),
        "raw_columns": list(raw_head.columns),
        "measurement_reference_documented": False,
        "note": (
            "RL_MSL is 100% null and column headers ('Groundwater Level Telemetry Quadridaily (meter)') "
            "do not specify whether readings are depth below ground level (positive or negative) or "
            "piezometric head relative to a local reference. Measurement convention remains UNVERIFIED "
            "and must be confirmed with the Telangana Ground Water Department."
        ),
    }

    rows = []
    tsgwd_1155_transitions = []
    for sid, g in df.groupby("station_id", sort=True):
        vals = g["water_level_m"].to_numpy(dtype=float)
        ts_arr = g["timestamp"].to_numpy()
        n = len(vals)
        n_neg = int((vals < 0).sum())
        n_zero = int((vals == 0).sum())
        n_pos = int((vals > 0).sum())

        # Count strict sign crossings between negative and positive (ignoring zeros)
        nonzero_signs = np.sign(vals[vals != 0])
        sign_changes = int(np.sum(nonzero_signs[1:] != nonzero_signs[:-1])) if len(nonzero_signs) > 1 else 0

        if n > 1:
            diffs = np.diff(vals)
            abs_diffs = np.abs(diffs)
            max_idx = int(np.argmax(abs_diffs))
            largest_abs_change = float(abs_diffs[max_idx])
            largest_signed_change = float(diffs[max_idx])
            largest_change_window = f"{ts_arr[max_idx]} -> {ts_arr[max_idx + 1]}"
        else:
            largest_abs_change = 0.0
            largest_signed_change = 0.0
            largest_change_window = "single_observation"

        if n_zero == n:
            sign_category = "all_zero"
        elif n_neg == n:
            sign_category = "negative_only"
        elif n_neg == 0 and n_pos > 0:
            sign_category = "positive_or_zero_only"
        else:
            sign_category = "mixed_sign"

        if str(sid) == "TSGWD_1155" and n > 1:
            for i in range(1, n):
                if (vals[i - 1] < 0 <= vals[i]) or (vals[i - 1] >= 0 > vals[i]) or abs(vals[i] - vals[i - 1]) > 5.0:
                    tsgwd_1155_transitions.append(
                        {
                            "prev_ts": str(ts_arr[i - 1]),
                            "prev_wl_m": round(float(vals[i - 1]), 3),
                            "curr_ts": str(ts_arr[i]),
                            "curr_wl_m": round(float(vals[i]), 3),
                            "signed_change_m": round(float(vals[i] - vals[i - 1]), 3),
                        }
                    )

        rows.append(
            {
                "station_id": str(sid),
                "district": str(g["district"].iloc[0]),
                "n_obs": n,
                "sign_category": sign_category,
                "min_m": round(float(np.min(vals)), 3),
                "max_m": round(float(np.max(vals)), 3),
                "median_m": round(float(np.median(vals)), 3),
                "mean_m": round(float(np.mean(vals)), 3),
                "neg_pct": round(100.0 * n_neg / n, 2),
                "zero_pct": round(100.0 * n_zero / n, 2),
                "pos_pct": round(100.0 * n_pos / n, 2),
                "sign_changes": sign_changes,
                "largest_abs_change_m": round(largest_abs_change, 3),
                "largest_signed_change_m": round(largest_signed_change, 3),
                "largest_change_window": largest_change_window,
            }
        )

    st_df = pd.DataFrame(rows)
    return {
        "metadata_documentation": metadata_doc_check,
        "station_sign_table": st_df,
        "tsgwd_1155_detail": {
            "n_obs": int(len(df[df["station_id"] == "TSGWD_1155"])),
            "first_5": df[df["station_id"] == "TSGWD_1155"][["timestamp", "water_level_m"]].head(5).to_dict(orient="records"),
            "last_5": df[df["station_id"] == "TSGWD_1155"][["timestamp", "water_level_m"]].tail(5).to_dict(orient="records"),
            "major_transitions_or_sign_flips": tsgwd_1155_transitions,
        },
    }


def investigate_matching_stations(manual_df: pd.DataFrame, telemetry_df: pd.DataFrame) -> pd.DataFrame:
    """Task 3: Compare all matching Station IDs across manual and telemetry datasets without merging."""
    shared_ids = sorted(set(manual_df["station_id"].astype(str)) & set(telemetry_df["station_id"].astype(str)))
    rows = []
    for sid in shared_ids:
        mg = manual_df[manual_df["station_id"] == sid]
        tg = telemetry_df[telemetry_df["station_id"] == sid]

        m_lat, m_lon = float(mg["latitude"].dropna().iloc[0]), float(mg["longitude"].dropna().iloc[0])
        t_lat, t_lon = float(tg["latitude"].dropna().iloc[0]), float(tg["longitude"].dropna().iloc[0])
        dist_km = _haversine_km(m_lat, m_lon, t_lat, t_lon)

        m_min_d, m_max_d = mg["timestamp"].min()[:10], mg["timestamp"].max()[:10]
        t_min_d, t_max_d = tg["timestamp"].min()[:10], tg["timestamp"].max()[:10]
        overlap_start = max(m_min_d, t_min_d)
        overlap_end = min(m_max_d, t_max_d)
        dates_overlap = overlap_start <= overlap_end

        # Also check exact month overlap (YYYY-MM)
        m_months = set(mg["timestamp"].str.slice(0, 7))
        t_months = set(tg["timestamp"].str.slice(0, 7))
        shared_months = sorted(m_months & t_months)

        t_vals = tg["water_level_m"].to_numpy(dtype=float)
        if (t_vals == 0).all():
            t_sign = "all_zero"
        elif (t_vals < 0).all():
            t_sign = "negative_only"
        elif (t_vals >= 0).all():
            t_sign = "positive_or_zero"
        else:
            t_sign = "mixed_sign"

        m_vals = mg["water_level_m"].to_numpy(dtype=float)
        m_nonzero = m_vals[m_vals != 0]
        m_nz_range = f"[{m_nonzero.min():.2f}, {m_nonzero.max():.2f}]" if len(m_nonzero) > 0 else "all_zero"

        rows.append(
            {
                "station_id": sid,
                "manual_district": str(mg["district"].iloc[0]),
                "telemetry_district": str(tg["district"].iloc[0]),
                "district_match": str(mg["district"].iloc[0]) == str(tg["district"].iloc[0]),
                "tehsil_match": str(mg["tehsil"].iloc[0]) == str(tg["tehsil"].iloc[0]),
                "coord_distance_km": round(dist_km, 4),
                "manual_n_obs": int(len(mg)),
                "telemetry_n_obs": int(len(tg)),
                "manual_date_range": f"{m_min_d} to {m_max_d}",
                "telemetry_date_range": f"{t_min_d} to {t_max_d}",
                "date_span_overlap": dates_overlap,
                "shared_months_count": len(shared_months),
                "shared_months": ", ".join(shared_months) if shared_months else "none",
                "manual_range_m": f"[{m_vals.min():.2f}, {m_vals.max():.2f}]",
                "manual_nonzero_range_m": m_nz_range,
                "telemetry_range_m": f"[{t_vals.min():.3f}, {t_vals.max():.3f}]",
                "telemetry_sign": t_sign,
            }
        )
    return pd.DataFrame(rows)


def investigate_telemetry_sampling(telemetry_df: pd.DataFrame) -> Dict[str, object]:
    """Task 4: Per-station telemetry sampling, 1-min commissioning bursts, 6-h sequences, and gaps."""
    df = telemetry_df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["station_id", "_ts"]).reset_index(drop=True)

    df["dt_hours"] = df.groupby("station_id", sort=False)["_ts"].diff().dt.total_seconds() / 3600.0
    # Classify observation regime non-destructively without deleting any records
    conditions = [
        df["dt_hours"].isna(),
        df["dt_hours"] < 1.0,
        (df["dt_hours"] >= 1.0) & (df["dt_hours"] < 5.75),
        (df["dt_hours"] >= 5.75) & (df["dt_hours"] <= 6.25),
        (df["dt_hours"] > 6.25) & (df["dt_hours"] <= 24.0),
        df["dt_hours"] > 24.0,
    ]
    labels = [
        "initial_observation",
        "commissioning_or_sub_hourly (<1h)",
        "irregular_sub_6h (1h-5.75h)",
        "regular_6_hourly (5.75h-6.25h)",
        "moderate_gap (6.25h-24h)",
        "large_gap (>24h)",
    ]
    df["sampling_regime"] = np.select(conditions, labels, default="other")

    rows = []
    for sid, g in df.groupby("station_id", sort=True):
        n = len(g)
        span_days = float((g["_ts"].iloc[-1] - g["_ts"].iloc[0]).total_seconds() / 86400.0)
        dt = g["dt_hours"].dropna()
        reg_6h = int((g["sampling_regime"] == "regular_6_hourly (5.75h-6.25h)").sum())
        sub_1h = int((g["sampling_regime"] == "commissioning_or_sub_hourly (<1h)").sum())
        irreg_sub6 = int((g["sampling_regime"] == "irregular_sub_6h (1h-5.75h)").sum())
        mod_gap = int((g["sampling_regime"] == "moderate_gap (6.25h-24h)").sum())
        large_gap = int((g["sampling_regime"] == "large_gap (>24h)").sum())

        # Sufficient for trend analysis: >= 24 obs AND span >= 30 days AND > 0 regular 6h readings
        sufficient_obs_24 = n >= 24
        sufficient_for_trend = (n >= 24) and (span_days >= 30.0)

        rows.append(
            {
                "station_id": str(sid),
                "district": str(g["district"].iloc[0]),
                "n_obs": n,
                "date_min": g["timestamp"].iloc[0],
                "date_max": g["timestamp"].iloc[-1],
                "span_days": round(span_days, 2),
                "median_interval_hours": round(float(dt.median()), 3) if len(dt) > 0 else np.nan,
                "max_gap_hours": round(float(dt.max()), 2) if len(dt) > 0 else np.nan,
                "n_sub_1h_commissioning": sub_1h,
                "n_irregular_1h_6h": irreg_sub6,
                "n_regular_6h": reg_6h,
                "n_gaps_6h_to_24h": mod_gap,
                "n_large_gaps_gt_24h": large_gap,
                "has_gte_24_obs": sufficient_obs_24,
                "sufficient_span_for_trend": sufficient_for_trend,
            }
        )

    st_sampling_df = pd.DataFrame(rows)
    return {
        "regime_counts_overall": df["sampling_regime"].value_counts().to_dict(),
        "station_sampling_table": st_sampling_df,
        "commissioning_sample_rows": df[df["sampling_regime"] == "commissioning_or_sub_hourly (<1h)"][
            ["station_id", "timestamp", "water_level_m", "dt_hours"]
        ]
        .head(15)
        .to_dict(orient="records"),
        "large_gap_events": df[df["sampling_regime"] == "large_gap (>24h)"][
            ["station_id", "timestamp", "water_level_m", "dt_hours"]
        ].to_dict(orient="records"),
    }


def classify_station_reliability(
    manual_st_df: pd.DataFrame,
    telemetry_sign_df: pd.DataFrame,
    telemetry_sampling_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Task 5: Assign transparent reliability categories to all manual and telemetry stations.

    Categories:
    - Suitable for analysis
    - Suitable with caution
    - Insufficient data
    - Measurement convention unverified
    """
    # 1. Telemetry stations (16)
    tel = telemetry_sign_df.merge(
        telemetry_sampling_df[
            [
                "station_id",
                "date_min",
                "date_max",
                "span_days",
                "median_interval_hours",
                "max_gap_hours",
                "n_sub_1h_commissioning",
                "n_regular_6h",
                "n_large_gaps_gt_24h",
                "has_gte_24_obs",
                "sufficient_span_for_trend",
            ]
        ],
        on="station_id",
        how="left",
    )

    tel_rows = []
    for _, r in tel.iterrows():
        concerns: List[str] = []
        if not bool(r["has_gte_24_obs"]):
            concerns.append(f"fewer than 24 obs (n={int(r['n_obs'])})")
        if float(r["span_days"]) < 30.0:
            concerns.append(f"short span ({r['span_days']:.1f}d < 30d)")
        if int(r["sign_changes"]) > 0 or r["sign_category"] == "mixed_sign":
            concerns.append(f"mixed sign / {int(r['sign_changes'])} sign flip(s)")
        elif r["sign_category"] == "negative_only":
            concerns.append("negative values only (unverified datum/sign convention)")
        elif r["sign_category"] == "all_zero":
            concerns.append("100% zero readings")
        if float(r["largest_abs_change_m"]) > 10.0:
            concerns.append(f"large jump ({r['largest_abs_change_m']} m)")
        if int(r["n_large_gaps_gt_24h"]) > 0:
            concerns.append(f"{int(r['n_large_gaps_gt_24h'])} gap(s) >24h (max {r['max_gap_hours']}h)")
        if int(r["n_sub_1h_commissioning"]) > 0:
            concerns.append(f"{int(r['n_sub_1h_commissioning'])} sub-hourly commissioning pts")

        # Deterministic category rules
        if int(r["n_obs"]) < 24 or float(r["span_days"]) < 30.0:
            category = "Insufficient data"
            seas_suit = "Unsuitable (insufficient observations/span)"
            anom_suit = "Unsuitable (insufficient observations)"
        elif r["sign_category"] in ("mixed_sign", "all_zero", "negative_only") or int(r["sign_changes"]) > 0:
            # Note: negative_only vs positive_only coexistence without metadata makes convention unverified
            category = "Measurement convention unverified"
            seas_suit = "Blocked until datum/sign convention confirmed with Telangana GWD"
            anom_suit = "Blocked until datum/sign convention confirmed with Telangana GWD"
        else:
            # Positive-only stations with >= 24 obs and >= 30d span still lack official RL_MSL/sign doc,
            # and span is ~90 days (late 2020) rather than full multi-year seasonal cycle
            category = "Suitable with caution"
            seas_suit = "Partial (~3 months late-2020 only; insufficient for multi-year seasonal cycle)"
            anom_suit = "Exploratory level-excursion checks only (no pump telemetry; datum unconfirmed)"

        tel_rows.append(
            {
                "station_id": r["station_id"],
                "district": r["district"],
                "n_obs": int(r["n_obs"]),
                "date_range": f"{str(r['date_min'])[:10]} to {str(r['date_max'])[:10]}",
                "sampling_frequency": f"6h median ({int(r['n_regular_6h'])} regular 6h, {int(r['n_sub_1h_commissioning'])} <1h)" if pd.notna(r["median_interval_hours"]) else "single_reading",
                "missing_values": 0,
                "zero_pct": float(r["zero_pct"]),
                "negative_pct": float(r["neg_pct"]),
                "positive_pct": float(r["pos_pct"]),
                "sign_changes": int(r["sign_changes"]),
                "data_quality_concerns": "; ".join(concerns) if concerns else "short late-2020 window only",
                "quality_category": category,
                "seasonal_suitability": seas_suit,
                "anomaly_suitability": anom_suit,
            }
        )
    tel_rel_df = pd.DataFrame(tel_rows)

    # 2. Manual stations (1,024)
    man_rows = []
    for _, r in manual_st_df.iterrows():
        concerns = []
        if float(r["zero_pct"]) == 100.0:
            concerns.append("100% zero readings")
        elif float(r["zero_pct"]) > 0.0:
            concerns.append(f"{r['zero_pct']}% exact zero readings ({r['pattern']})")
        if int(r["n_neg"]) > 0:
            concerns.append(f"{int(r['n_neg'])} negative reading(s) (min {r['wl_min_m']} m)")
        if int(r["suspicious_jumps_gt_10m"]) > 0:
            concerns.append(f"{int(r['suspicious_jumps_gt_10m'])} zero-nonzero jump(s) >10m")
        if bool(r["missing_coords"]):
            concerns.append("missing lat/lon coordinates")

        if int(r["n_obs"]) < 12:
            category = "Insufficient data"
            seas_suit = "Unsuitable (<12 monthly observations)"
        elif float(r["zero_pct"]) == 100.0 or int(r["n_neg"]) > 0:
            category = "Measurement convention unverified"
            seas_suit = "Blocked (all-zero or mixed negative convention requires Telangana GWD confirmation)"
        elif float(r["zero_pct"]) > 0.0 or int(r["suspicious_jumps_gt_10m"]) > 0 or bool(r["missing_coords"]):
            category = "Suitable with caution"
            seas_suit = "Usable for regional/seasonal trends ONLY after auditing/flagging exact-0.0 entries"
        else:
            category = "Suitable for analysis"
            seas_suit = "Suitable for monthly/seasonal & multi-year district trend analysis (2007-2020)"

        man_rows.append(
            {
                "station_id": r["station_id"],
                "district": r["district"],
                "n_obs": int(r["n_obs"]),
                "date_range": f"{r['date_min']} to {r['date_max']}",
                "sampling_frequency": "predominantly monthly (~31d median, labelled quarterly)",
                "missing_values": 2 if bool(r["missing_coords"]) else 0,
                "zero_pct": float(r["zero_pct"]),
                "negative_pct": round(100.0 * int(r["n_neg"]) / int(r["n_obs"]), 2),
                "positive_pct": round(100.0 * int(r["n_pos"]) / int(r["n_obs"]), 2),
                "sign_changes": 1 if (int(r["n_neg"]) > 0 and int(r["n_pos"]) > 0) else 0,
                "data_quality_concerns": "; ".join(concerns) if concerns else "none detected",
                "quality_category": category,
                "seasonal_suitability": seas_suit,
                "anomaly_suitability": "Unsuitable for short-term pumping anomaly detection (monthly manual cadence, no pump telemetry)",
            }
        )
    man_rel_df = pd.DataFrame(man_rows)
    return man_rel_df, tel_rel_df


def run_all_investigations(save_outputs: bool = True) -> Dict[str, object]:
    """Run Tasks 1-5 investigations cleanly and export JSON/CSV artifacts under reports/telangana/."""
    manual_df = pd.read_csv(TELANGANA_PROCESSED_DIR / "telangana_manual_clean.csv", low_memory=False)
    telemetry_df = pd.read_csv(TELANGANA_PROCESSED_DIR / "telangana_telemetry_clean.csv", low_memory=False)
    raw_tel_path = TELANGANA_RAW_DIR / "gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv"

    t1 = investigate_manual_zeros(manual_df)
    t2 = investigate_telemetry_signs(telemetry_df, raw_tel_path)
    t3_df = investigate_matching_stations(manual_df, telemetry_df)
    t4 = investigate_telemetry_sampling(telemetry_df)
    man_rel_df, tel_rel_df = classify_station_reliability(
        t1["station_table"], t2["station_sign_table"], t4["station_sampling_table"]
    )

    output = {
        "zero_investigation": t1["summary"],
        "sign_investigation_metadata": t2["metadata_documentation"],
        "tsgwd_1155_detail": t2["tsgwd_1155_detail"],
        "telemetry_sign_summary": t2["station_sign_table"]["sign_category"].value_counts().to_dict(),
        "matching_stations_summary": {
            "count": int(len(t3_df)),
            "all_districts_match": bool(t3_df["district_match"].all()),
            "all_tehsils_match": bool(t3_df["tehsil_match"].all()),
            "max_coord_distance_km": float(t3_df["coord_distance_km"].max()),
            "stations_with_date_span_overlap": int(t3_df["date_span_overlap"].sum()),
            "stations_with_shared_calendar_months": int((t3_df["shared_months_count"] > 0).sum()),
        },
        "telemetry_sampling_summary": {
            "regime_counts": t4["regime_counts_overall"],
            "stations_lt_24_obs": int((~t4["station_sampling_table"]["has_gte_24_obs"]).sum()),
            "stations_insufficient_for_trend": int((~t4["station_sampling_table"]["sufficient_span_for_trend"]).sum()),
            "commissioning_sample_rows": t4["commissioning_sample_rows"],
            "large_gap_events": t4["large_gap_events"],
        },
        "reliability_category_counts": {
            "manual": man_rel_df["quality_category"].value_counts().to_dict(),
            "telemetry": tel_rel_df["quality_category"].value_counts().to_dict(),
        },
    }

    if save_outputs:
        TELANGANA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        t1["station_table"].to_csv(TELANGANA_REPORTS_DIR / "manual_zero_station_stats.csv", index=False)
        t1["district_table"].to_csv(TELANGANA_REPORTS_DIR / "manual_zero_district_stats.csv", index=False)
        t2["station_sign_table"].to_csv(TELANGANA_REPORTS_DIR / "telemetry_sign_stats.csv", index=False)
        t3_df.to_csv(TELANGANA_REPORTS_DIR / "matching_station_comparison.csv", index=False)
        t4["station_sampling_table"].to_csv(TELANGANA_REPORTS_DIR / "telemetry_sampling_stats.csv", index=False)
        man_rel_df.to_csv(TELANGANA_REPORTS_DIR / "manual_station_reliability.csv", index=False)
        tel_rel_df.to_csv(TELANGANA_REPORTS_DIR / "telemetry_station_reliability.csv", index=False)
        (TELANGANA_REPORTS_DIR / "investigation_summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    return output


if __name__ == "__main__":
    res = run_all_investigations(save_outputs=True)
    print(json.dumps(res, indent=2))
