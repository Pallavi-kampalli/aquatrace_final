"""Future feature-engineering helpers for real cleaned Telangana groundwater datasets.

Reuses existing AQUATRACE seasonal utilities (`get_seasonal_period`,
`mann_kendall_test`, `safe_theil_sen_slope`) to compute strictly valid
groundwater-level-only features.

Never generates pump_current, pump_voltage, pump_runtime, registered_flow,
registered_volume, or pumping-event drawdown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.groundwater_dynamics import get_seasonal_period
from src.training.train_seasonal import mann_kendall_test, safe_theil_sen_slope

ALLOWED_TELANGANA_FEATURES = [
    "level_change",
    "level_change_rate",
    "rolling_level_mean",
    "rolling_level_std",
    "monthly_groundwater_mean",
    "seasonal_groundwater_change",
    "yearly_groundwater_trend",
]


def prepare_telangana_groundwater_features(
    clean_df: pd.DataFrame,
    rolling_window: int = 3,
    min_trend_obs: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive safe groundwater-level-only features from one cleaned Telangana dataset.

    Preserves each station's original sign convention; does NOT compute pumping
    drawdown or infer pump telemetry.

    Returns:
        obs_features_df: Observation-level DataFrame with causal change, rolling, and seasonal features.
        station_trends_df: Per-station yearly/overall Theil-Sen & Mann-Kendall trend summary.
    """
    df = clean_df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values(["station_id", "_ts"], kind="mergesort").reset_index(drop=True)

    df["year"] = df["_ts"].dt.year
    df["year_month"] = df["_ts"].dt.strftime("%Y-%m")
    df["seasonal_period"] = df["_ts"].dt.month.map(get_seasonal_period)

    # Consecutive level change & rate (per station, normalized by elapsed days)
    grp = df.groupby("station_id", sort=False)
    df["level_change"] = grp["water_level_m"].diff()
    dt_days = grp["_ts"].diff().dt.total_seconds() / 86400.0
    df["level_change_rate"] = np.where(dt_days > 0, df["level_change"] / dt_days, np.nan)

    # Causal rolling statistics per station (no future leakage)
    df["rolling_level_mean"] = (
        grp["water_level_m"].transform(lambda s: s.rolling(window=rolling_window, min_periods=1).mean())
    )
    df["rolling_level_std"] = (
        grp["water_level_m"].transform(lambda s: s.rolling(window=rolling_window, min_periods=2).std())
    )

    # Monthly groundwater mean per station & year-month
    df["monthly_groundwater_mean"] = (
        df.groupby(["station_id", "year_month"], sort=False)["water_level_m"].transform("mean")
    )

    # Seasonal groundwater change: change in station seasonal mean vs previous season
    seas_order = (
        df.groupby(["station_id", "year", "seasonal_period"], sort=False, as_index=False)
        .agg(season_mean=("water_level_m", "mean"), first_ts=("_ts", "min"))
        .sort_values(["station_id", "first_ts"])
    )
    seas_order["seasonal_groundwater_change"] = seas_order.groupby("station_id", sort=False)["season_mean"].diff()
    df = df.merge(
        seas_order[["station_id", "year", "seasonal_period", "seasonal_groundwater_change"]],
        on=["station_id", "year", "seasonal_period"],
        how="left",
    )

    # Station-level yearly / multi-year Theil-Sen trend (m/year) & Mann-Kendall test
    trend_rows = []
    for sid, g in df.groupby("station_id", sort=True):
        vals = g["water_level_m"].to_numpy(dtype=float)
        ts_arr = g["_ts"].to_numpy()
        valid = ~np.isnan(vals)
        n_valid = int(valid.sum())
        if n_valid >= min_trend_obs:
            # Convert elapsed time to years so slope has clear units (m/year)
            dt_years = (ts_arr[valid] - ts_arr[valid][0]).astype("timedelta64[s]").astype(float) / (86400.0 * 365.25)
            # Re-index evenly if timestamps identical, else use safe_theil_sen_slope on annual means / step
            yearly_means = g.groupby("year", sort=True)["water_level_m"].mean().dropna()
            if len(yearly_means) >= 3:
                slope_per_year = safe_theil_sen_slope(yearly_means.to_numpy(dtype=float))
                mk_z, mk_p = mann_kendall_test(yearly_means.to_numpy(dtype=float))
            else:
                slope_per_step = safe_theil_sen_slope(vals[valid])
                span_yrs = max(1e-3, float(dt_years[-1]))
                slope_per_year = slope_per_step * (n_valid / span_yrs)
                mk_z, mk_p = mann_kendall_test(vals[valid])
            sufficient = True
        else:
            slope_per_year, mk_z, mk_p, sufficient = np.nan, np.nan, np.nan, False

        trend_rows.append(
            {
                "station_id": sid,
                "district": g["district"].iloc[0],
                "source_type": g["source_type"].iloc[0],
                "n_valid_obs": n_valid,
                "sufficient_for_trend": sufficient,
                "yearly_groundwater_trend": round(float(slope_per_year), 4) if pd.notna(slope_per_year) else np.nan,
                "mann_kendall_z": round(float(mk_z), 4) if pd.notna(mk_z) else np.nan,
                "mann_kendall_p_value": round(float(mk_p), 4) if pd.notna(mk_p) else np.nan,
            }
        )

    station_trends_df = pd.DataFrame(trend_rows)
    df = df.merge(
        station_trends_df[["station_id", "yearly_groundwater_trend"]],
        on="station_id",
        how="left",
    )
    df = df.drop(columns=["_ts", "year", "year_month"])
    return df, station_trends_df
