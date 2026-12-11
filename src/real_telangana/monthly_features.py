"""Monthly feature engineering for real Telangana manual groundwater records.

Experimental module kept separate from synthetic pipelines and existing Model D.
Uses actual timestamps without creating artificial daily observations or
interpolating missing readings. Reuses `get_seasonal_period` and
`mann_kendall_test` from existing AQUATRACE modules.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from src.simulation.groundwater_dynamics import get_seasonal_period
from src.training.train_seasonal import mann_kendall_test

DAYS_PER_MONTH = 30.4375
DAYS_PER_YEAR = 365.25


def select_eligible_manual_subset(
    manual_clean_df: pd.DataFrame,
    min_obs: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply documented eligibility filter without modifying or discarding source data.

    Eligibility criteria (matching 'Suitable for analysis' in station_reliability_report.md):
    1. source_type == 'manual' and data_source == 'REAL_TELANGANA_GWD' (never mixed with telemetry).
    2. observation count >= min_obs.
    3. 0 exact zero readings (avoids unverified 2007-2016 zero-entry regime).
    4. 0 negative readings (consistent positive scale; datum/RL_MSL still unverified).
    5. Valid non-null latitude and longitude coordinates.
    """
    df = manual_clean_df.copy()
    is_manual_real = (df["source_type"] == "manual") & (df["data_source"] == "REAL_TELANGANA_GWD")
    df = df.loc[is_manual_real].copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["_ts", "water_level_m"]).sort_values(["station_id", "_ts"], kind="mergesort")

    audit_rows: List[Dict[str, object]] = []
    eligible_ids: List[str] = []

    for sid, g in df.groupby("station_id", sort=True):
        vals = g["water_level_m"].to_numpy(dtype=float)
        n_obs = len(vals)
        n_zero = int((vals == 0.0).sum())
        n_neg = int((vals < 0.0).sum())
        has_coords = bool(g["latitude"].notna().all() and g["longitude"].notna().all())

        # Check consecutive zero/non-zero jumps > 10m (0 by construction when n_zero == 0)
        reasons = []
        if n_obs < min_obs:
            reasons.append(f"n_obs<{min_obs}")
        if n_zero > 0:
            reasons.append(f"exact_zeros={n_zero}")
        if n_neg > 0:
            reasons.append(f"negative_values={n_neg}")
        if not has_coords:
            reasons.append("missing_coordinates")

        eligible = len(reasons) == 0
        if eligible:
            eligible_ids.append(str(sid))

        audit_rows.append(
            {
                "station_id": str(sid),
                "district": str(g["district"].iloc[0]),
                "n_obs": n_obs,
                "n_zero": n_zero,
                "n_neg": n_neg,
                "has_coords": has_coords,
                "eligible": eligible,
                "exclusion_reasons": "; ".join(reasons) if reasons else "none",
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    eligible_df = df[df["station_id"].isin(eligible_ids)].drop(columns=["_ts"]).reset_index(drop=True)
    return eligible_df, audit_df


def _mann_kendall_s_statistic(series: np.ndarray) -> float:
    """Compute exact Mann-Kendall S-statistic (tie-agnostic pairwise sign sum)."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return 0.0
    iu = np.triu_indices(n, k=1)
    return float(np.sum(np.sign(x[iu[1]] - x[iu[0]])))


def compute_station_monthly_features(
    station_df: pd.DataFrame,
    min_trend_obs: int = 24,
    min_span_years: float = 2.0,
    min_completeness: float = 0.60,
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute observation-level and station-level monthly features using actual elapsed time.

    Never interpolates missing months or fabricates daily points.
    Preserves original sign convention and reports neutral trend directions
    ('INCREASING_MEASURED_VALUE', 'DECREASING_MEASURED_VALUE', 'NO_SIGNIFICANT_TREND',
    'INSUFFICIENT_EVIDENCE') without assuming unverified depletion semantics.
    """
    g = station_df.copy()
    g["_ts"] = pd.to_datetime(g["timestamp"], errors="coerce")
    g = g.dropna(subset=["_ts", "water_level_m"]).sort_values("_ts", kind="mergesort").reset_index(drop=True)

    n_obs = len(g)
    if n_obs == 0:
        raise ValueError("Cannot compute monthly features for empty station DataFrame.")

    sid = str(g["station_id"].iloc[0])
    district = str(g["district"].iloc[0])

    # Elapsed-time differences (no fixed-interval assumption)
    g["monthly_level_change"] = g["water_level_m"].diff()
    dt_days = g["_ts"].diff().dt.total_seconds() / 86400.0
    dt_months = dt_days / DAYS_PER_MONTH
    g["elapsed_days"] = dt_days.round(2)
    g["monthly_change_rate"] = np.where(dt_months > 0.0, g["monthly_level_change"] / dt_months, np.nan)

    # Time-based causal rolling windows on actual irregular timestamps
    ts_indexed = g.set_index("_ts")["water_level_m"]
    g["rolling_3_month_mean"] = ts_indexed.rolling("92D", min_periods=2).mean().to_numpy()
    g["rolling_6_month_mean"] = ts_indexed.rolling("183D", min_periods=3).mean().to_numpy()
    g["rolling_12_month_mean"] = ts_indexed.rolling("365D", min_periods=6).mean().to_numpy()
    g["rolling_12_month_std"] = ts_indexed.rolling("365D", min_periods=6).std(ddof=1).to_numpy()

    g["year"] = g["_ts"].dt.year
    g["year_month"] = g["_ts"].dt.strftime("%Y-%m")
    g["seasonal_period"] = g["_ts"].dt.month.map(get_seasonal_period)
    g["annual_groundwater_mean"] = g.groupby("year")["water_level_m"].transform("mean")

    # Data completeness: unique observed calendar months / expected months in [first_month, last_month]
    start_ts = g["_ts"].iloc[0]
    end_ts = g["_ts"].iloc[-1]
    span_years = float((end_ts - start_ts).total_seconds() / (86400.0 * DAYS_PER_YEAR))
    expected_months = (end_ts.year - start_ts.year) * 12 + (end_ts.month - start_ts.month) + 1
    observed_unique_months = int(g["year_month"].nunique())
    data_completeness = float(min(1.0, observed_unique_months / max(1, expected_months)))
    missing_months_count = max(0, expected_months - observed_unique_months)

    # Long-term trend on actual elapsed years (not observation index)
    vals = g["water_level_m"].to_numpy(dtype=float)
    t_years = ((g["_ts"] - start_ts).dt.total_seconds() / (86400.0 * DAYS_PER_YEAR)).to_numpy(dtype=float)

    sufficient = (n_obs >= min_trend_obs) and (span_years >= min_span_years) and (data_completeness >= min_completeness)

    if n_obs >= 6 and span_years > 0.0:
        res = theilslopes(vals, t_years, alpha=0.95)
        slope = float(res.slope)
        ci_low = float(res.low_slope)
        ci_high = float(res.high_slope)
        mk_s = _mann_kendall_s_statistic(vals)
        mk_z, mk_p = mann_kendall_test(vals)
    else:
        slope = ci_low = ci_high = np.nan
        mk_s = mk_z = np.nan
        mk_p = 1.0

    if not sufficient or np.isnan(slope):
        trend_direction = "INSUFFICIENT_EVIDENCE"
    elif mk_p < alpha and slope > 0.0:
        trend_direction = "INCREASING_MEASURED_VALUE"
    elif mk_p < alpha and slope < 0.0:
        trend_direction = "DECREASING_MEASURED_VALUE"
    else:
        trend_direction = "NO_SIGNIFICANT_TREND"

    g["observation_count"] = n_obs
    g["data_completeness"] = round(data_completeness, 4)
    g["yearly_trend_slope"] = round(slope, 5) if not np.isnan(slope) else np.nan
    g["mann_kendall_statistic"] = round(mk_s, 1) if not np.isnan(mk_s) else np.nan
    g["mann_kendall_p_value"] = round(float(mk_p), 6)
    g["trend_direction"] = trend_direction

    g = g.drop(columns=["_ts"])

    summary = {
        "station_id": sid,
        "district": district,
        "latitude": round(float(g["latitude"].iloc[0]), 6) if g["latitude"].notna().any() else np.nan,
        "longitude": round(float(g["longitude"].iloc[0]), 6) if g["longitude"].notna().any() else np.nan,
        "observation_count": n_obs,
        "date_min": str(g["timestamp"].iloc[0])[:10],
        "date_max": str(g["timestamp"].iloc[-1])[:10],
        "span_years": round(span_years, 2),
        "expected_months": expected_months,
        "observed_unique_months": observed_unique_months,
        "missing_months_count": missing_months_count,
        "data_completeness": round(data_completeness, 4),
        "median_interval_days": round(float(dt_days.median()), 2) if dt_days.notna().any() else np.nan,
        "wl_min_m": round(float(np.min(vals)), 3),
        "wl_median_m": round(float(np.median(vals)), 3),
        "wl_max_m": round(float(np.max(vals)), 3),
        "yearly_trend_slope": round(slope, 5) if not np.isnan(slope) else np.nan,
        "slope_ci_95_low": round(ci_low, 5) if not np.isnan(ci_low) else np.nan,
        "slope_ci_95_high": round(ci_high, 5) if not np.isnan(ci_high) else np.nan,
        "mann_kendall_statistic": round(mk_s, 1) if not np.isnan(mk_s) else np.nan,
        "mann_kendall_z": round(float(mk_z), 4) if not np.isnan(mk_z) else np.nan,
        "mann_kendall_p_value": round(float(mk_p), 6),
        "trend_direction": trend_direction,
        "sufficient_for_trend": bool(sufficient),
        "sign_convention_note": (
            "All values > 0 (positive-only), but RL_MSL/datum undocumented by Telangana GWD; "
            "if depth-below-ground, positive slope = deeper water; if piezometric head, positive slope = rising head."
        ),
    }
    return g, summary


def build_monthly_features(
    eligible_df: pd.DataFrame,
    min_trend_obs: int = 24,
    min_span_years: float = 2.0,
    min_completeness: float = 0.60,
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute monthly features and station trend summaries across all eligible stations."""
    obs_frames: List[pd.DataFrame] = []
    summaries: List[Dict[str, object]] = []
    for _, g in eligible_df.groupby("station_id", sort=True):
        feat_g, summ = compute_station_monthly_features(
            g,
            min_trend_obs=min_trend_obs,
            min_span_years=min_span_years,
            min_completeness=min_completeness,
            alpha=alpha,
        )
        obs_frames.append(feat_g)
        summaries.append(summ)

    obs_df = pd.concat(obs_frames, ignore_index=True) if obs_frames else pd.DataFrame()
    station_df = pd.DataFrame(summaries)
    return obs_df, station_df
