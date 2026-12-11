"""Compute Dataset 3 (seasonal_groundwater.csv) from Dataset 1, Dataset 2, and well metadata.

Produces daily regional rainfall totals, causal rolling accumulations, Telangana
seasonal period labels, peer-well context (excluding the target well), and
regional decline indicators without future data leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_SOURCE
from src.simulation.groundwater_dynamics import get_seasonal_period


def extract_consistent_daily_rainfall(monitoring_df: pd.DataFrame, tol: float = 1e-6) -> pd.DataFrame:
    """Group by well_id and calendar date, verify rainfall consistency, and extract one daily value.

    Repeated rainfall observations across multiple monitoring timestamps on the same
    well-date are NEVER summed. Raises ValueError if non-null rainfall values differ
    within any (well_id, date) group beyond `tol`.
    """
    work = monitoring_df[["well_id", "region_id"]].copy()
    work["date"] = monitoring_df["timestamp"].astype(str).str.slice(0, 10)
    work["rainfall_mm"] = pd.to_numeric(monitoring_df["rainfall_mm"], errors="coerce")

    grouped = work.groupby(["well_id", "date"], sort=False, as_index=False).agg(
        region_id=("region_id", "first"),
        daily_rainfall_mm=("rainfall_mm", "first"),
        rain_min=("rainfall_mm", "min"),
        rain_max=("rainfall_mm", "max"),
    )

    inconsistent = (
        grouped["rain_min"].notna()
        & grouped["rain_max"].notna()
        & ((grouped["rain_max"] - grouped["rain_min"]) > tol)
    )
    if inconsistent.any():
        bad = grouped.loc[inconsistent, ["well_id", "date", "rain_min", "rain_max"]].head(5)
        raise ValueError(
            "Inconsistent rainfall_mm values found within (well_id, date) groups; "
            f"expected repeated daily value. Examples:\n{bad.to_string(index=False)}"
        )

    grouped["daily_rainfall_mm"] = grouped["daily_rainfall_mm"].round(2)
    return grouped[["well_id", "region_id", "date", "daily_rainfall_mm"]]


def build_seasonal_groundwater_dataset(
    monitoring_df: pd.DataFrame,
    fingerprint_df: pd.DataFrame,
    wells_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build Dataset 3 (`seasonal_groundwater.csv`) with strict causal aggregation."""
    rain_daily = extract_consistent_daily_rainfall(monitoring_df)

    fp_sub = fingerprint_df[["well_id", "observation_date", "resting_water_level_m"]].rename(
        columns={"observation_date": "date"}
    )
    well_base = wells_df[["well_id", "region_id", "baseline_resting_water_depth_m"]]

    df = rain_daily.merge(fp_sub, on=["well_id", "date"], how="left")
    df = df.merge(well_base, on=["well_id", "region_id"], how="left")
    df["date_dt"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].str.slice(0, 7)
    df = df.sort_values(["well_id", "date_dt"]).reset_index(drop=True)

    # Causal month-to-date, rolling 7-day, and rolling 30-day rainfall per well
    df["monthly_rainfall_mm"] = (
        df.groupby(["well_id", "year_month"], sort=False)["daily_rainfall_mm"].cumsum().round(2)
    )
    df["rolling_7_day_rainfall_mm"] = (
        df.groupby("well_id", sort=False)
        .rolling("7D", on="date_dt")["daily_rainfall_mm"]
        .sum()
        .to_numpy()
        .round(2)
    )
    df["cumulative_30_day_rainfall_mm"] = (
        df.groupby("well_id", sort=False)
        .rolling("30D", on="date_dt")["daily_rainfall_mm"]
        .sum()
        .to_numpy()
        .round(2)
    )
    df["seasonal_period"] = df["date_dt"].dt.month.map(get_seasonal_period)

    # Per-well anomaly relative to its static baseline resting depth
    df["well_depth_anomaly_m"] = df["resting_water_level_m"] - df["baseline_resting_water_depth_m"]

    # Leave-one-out peer statistics within each (region_id, date)
    reg_stats = (
        df.groupby(["region_id", "date"], as_index=False)
        .agg(
            reg_sum_depth=("resting_water_level_m", "sum"),
            reg_cnt_depth=("resting_water_level_m", "count"),
            reg_med_anom=("well_depth_anomaly_m", "median"),
            reg_frac_stressed=("well_depth_anomaly_m", lambda s: float(np.mean(s.dropna() > 1.05)) if s.notna().any() else 0.0),
        )
    )

    df = df.merge(reg_stats, on=["region_id", "date"], how="left")

    has_self = df["resting_water_level_m"].notna().astype(int)
    self_val = df["resting_water_level_m"].fillna(0.0)
    peer_cnt = (df["reg_cnt_depth"] - has_self).clip(lower=0)
    peer_sum = df["reg_sum_depth"] - self_val
    df["nearby_well_count"] = peer_cnt.astype(int)
    df["nearby_well_average_depth_m"] = np.where(
        peer_cnt > 0,
        np.round(peer_sum / np.maximum(1, peer_cnt), 3),
        np.nan,
    )

    # Causal 7-day trailing regional trend (positive = deeper than baseline)
    reg_daily_trend = (
        reg_stats.sort_values(["region_id", "date"])
        .groupby("region_id", sort=False)["reg_med_anom"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
    )
    reg_stats["regional_groundwater_trend_m"] = reg_daily_trend.round(3)
    df = df.merge(
        reg_stats[["region_id", "date", "regional_groundwater_trend_m"]],
        on=["region_id", "date"],
        how="left",
    )

    # Regional decline indicator based on regional peer anomaly & proportion of stressed wells
    cond_decline = (df["regional_groundwater_trend_m"] >= 1.35) & (df["reg_frac_stressed"] >= 0.55)
    cond_watch = (df["regional_groundwater_trend_m"] >= 0.80) & (df["reg_frac_stressed"] >= 0.35)
    df["regional_decline_indicator"] = np.where(
        cond_decline,
        "REGIONAL_DECLINE",
        np.where(cond_watch, "WATCH_REGIONAL_DECLINE", "NORMAL"),
    )
    df["data_source"] = DATA_SOURCE

    cols = [
        "date",
        "region_id",
        "well_id",
        "daily_rainfall_mm",
        "rolling_7_day_rainfall_mm",
        "monthly_rainfall_mm",
        "cumulative_30_day_rainfall_mm",
        "seasonal_period",
        "regional_groundwater_trend_m",
        "nearby_well_average_depth_m",
        "nearby_well_count",
        "regional_decline_indicator",
        "data_source",
    ]
    return df[cols].sort_values(["region_id", "well_id", "date"]).reset_index(drop=True)
