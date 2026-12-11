"""Model D: Seasonal and regional groundwater trend analysis for AQUATRACE.

Primary statistical methods:
- Theil-Sen slope estimator (robust trend magnitude)
- Mann-Kendall trend test (non-parametric monotonic trend significance)
- Leave-one-out regional peer comparison (excluding target well)
- Rolling rainfall context (7-day & 30-day causal sums)
- Explicit minimum data sufficiency rules

Optional comparison: GradientBoostingClassifier benchmark.

Outputs:
- LOCALIZED_ANOMALY
- POSSIBLE_REGIONAL_DECLINE
- NO_SIGNIFICANT_REGIONAL_DECLINE
- INSUFFICIENT_EVIDENCE
"""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm, theilslopes
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import DEFAULT_SEED, EVENTS_DIR, METADATA_DIR, MODELS_DIR, PROCESSED_DIR
from src.evaluation.leakage_checks import assert_no_forbidden_features, make_chronological_masks

MODEL_VERSION = "1.0.0"

SEASONAL_OUTPUT_CLASSES = [
    "LOCALIZED_ANOMALY",
    "POSSIBLE_REGIONAL_DECLINE",
    "NO_SIGNIFICANT_REGIONAL_DECLINE",
    "INSUFFICIENT_EVIDENCE",
]

GB_COMPARE_NUM_FEATURES = [
    "local_anomaly_m",
    "peer_anomaly_m",
    "local_vs_peer_excess_m",
    "well_theil_sen_slope",
    "well_mk_z",
    "peer_theil_sen_slope",
    "peer_mk_z",
    "regional_groundwater_trend_m",
    "nearby_well_count",
    "daily_rainfall_mm",
    "rolling_7_day_rainfall_mm",
    "cumulative_30_day_rainfall_mm",
    "monthly_rainfall_mm",
]
GB_COMPARE_CAT_FEATURES = ["seasonal_period"]


def mann_kendall_test(series: np.ndarray) -> Tuple[float, float]:
    """Compute non-parametric Mann-Kendall Z-statistic and two-sided p-value."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 6:
        return 0.0, 1.0

    # Pairwise sign sum S
    diff = x[:, None] - x[None, :]
    # i < j corresponds to upper triangle of (x_j - x_i) = -diff[i, j]
    iu = np.triu_indices(n, k=1)
    s_stat = float(np.sum(np.sign(x[iu[1]] - x[iu[0]])))

    # Tie-corrected variance
    _, counts = np.unique(x, return_counts=True)
    tie_term = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if var_s <= 0:
        return 0.0, 1.0

    if s_stat > 0:
        z = (s_stat - 1.0) / math.sqrt(var_s)
    elif s_stat < 0:
        z = (s_stat + 1.0) / math.sqrt(var_s)
    else:
        z = 0.0
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p_val


def safe_theil_sen_slope(series: np.ndarray) -> float:
    """Compute Theil-Sen median slope (m/day) handling NaNs gracefully."""
    y = np.asarray(series, dtype=float)
    valid = ~np.isnan(y)
    if valid.sum() < 6:
        return 0.0
    t = np.arange(len(y), dtype=float)[valid]
    res = theilslopes(y[valid], t)
    return float(res.slope)


class SeasonalRegionalAnalyzer:
    """Statistical analyzer using Theil-Sen, Mann-Kendall, LOO peers, and rainfall context."""

    def __init__(
        self,
        peer_baseline_by_well: Dict[str, float],
        well_baseline_depth: Dict[str, float],
        min_window_obs: int = 10,
        min_peer_wells: int = 4,
        local_excess_threshold_m: float = 1.10,
        regional_anomaly_threshold_m: float = 1.25,
        dry_30d_rainfall_mm: float = 90.0,
        mk_alpha: float = 0.05,
        version: str = MODEL_VERSION,
    ) -> None:
        self.peer_baseline_by_well = dict(peer_baseline_by_well)
        self.well_baseline_depth = dict(well_baseline_depth)
        self.min_window_obs = int(min_window_obs)
        self.min_peer_wells = int(min_peer_wells)
        self.local_excess_threshold_m = float(local_excess_threshold_m)
        self.regional_anomaly_threshold_m = float(regional_anomaly_threshold_m)
        self.dry_30d_rainfall_mm = float(dry_30d_rainfall_mm)
        self.mk_alpha = float(mk_alpha)
        self.version = version
        self.features = GB_COMPARE_NUM_FEATURES + GB_COMPARE_CAT_FEATURES
        self.target_definition = (
            "4-class regional vs localized status: LOCALIZED_ANOMALY, POSSIBLE_REGIONAL_DECLINE, "
            "NO_SIGNIFICANT_REGIONAL_DECLINE, or INSUFFICIENT_EVIDENCE."
        )
        self.preprocessing_requirements = (
            "Requires trailing 21-day well resting_water_level_m, leave-one-out peer average depth "
            "(nearby_well_average_depth_m), peer count, and rolling rainfall features."
        )

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Classify rows using data-sufficiency rules + statistical trend & peer thresholds."""
        n = len(df)
        preds = np.full(n, "NO_SIGNIFICANT_REGIONAL_DECLINE", dtype=object)

        n_obs = pd.to_numeric(df.get("window_valid_obs", pd.Series(np.full(n, self.min_window_obs))), errors="coerce").fillna(0).to_numpy()
        peer_cnt = pd.to_numeric(df.get("nearby_well_count", pd.Series(np.zeros(n))), errors="coerce").fillna(0).to_numpy()
        local_anom = pd.to_numeric(df.get("local_anomaly_m", pd.Series(np.full(n, np.nan))), errors="coerce").to_numpy()
        peer_anom = pd.to_numeric(df.get("peer_anomaly_m", pd.Series(np.full(n, np.nan))), errors="coerce").to_numpy()
        excess = pd.to_numeric(df.get("local_vs_peer_excess_m", pd.Series(np.full(n, np.nan))), errors="coerce").to_numpy()
        w_slope = pd.to_numeric(df.get("well_theil_sen_slope", pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).to_numpy()
        w_p = pd.to_numeric(df.get("well_mk_p_value", pd.Series(np.ones(n))), errors="coerce").fillna(1.0).to_numpy()
        p_slope = pd.to_numeric(df.get("peer_theil_sen_slope", pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).to_numpy()
        p_p = pd.to_numeric(df.get("peer_mk_p_value", pd.Series(np.ones(n))), errors="coerce").fillna(1.0).to_numpy()
        reg_trend = pd.to_numeric(df.get("regional_groundwater_trend_m", pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).to_numpy()
        rain_30 = pd.to_numeric(df.get("cumulative_30_day_rainfall_mm", pd.Series(np.full(n, 999.0))), errors="coerce").fillna(999.0).to_numpy()

        insufficient = (
            (n_obs < self.min_window_obs)
            | (peer_cnt < self.min_peer_wells)
            | np.isnan(local_anom)
            | np.isnan(peer_anom)
        )

        # Regional decline: peer anomaly elevated OR statistically significant declining peer trend during dry/moderate rainfall
        sig_peer_decline = (p_p < self.mk_alpha) & (p_slope > 0.025) & (peer_anom >= 0.75) & (rain_30 <= self.dry_30d_rainfall_mm * 1.6)
        regional_decline = (~insufficient) & (
            (peer_anom >= self.regional_anomaly_threshold_m)
            | (reg_trend >= self.regional_anomaly_threshold_m)
            | sig_peer_decline
        )

        # Localized anomaly: target well deviates significantly deeper than regional peers (even if peers stable)
        sig_local_trend = (w_p < self.mk_alpha) & (w_slope > 0.04) & (excess >= 0.70) & (~regional_decline)
        localized_anom = (~insufficient) & (~regional_decline) & (
            (excess >= self.local_excess_threshold_m) | sig_local_trend
        )

        preds[regional_decline] = "POSSIBLE_REGIONAL_DECLINE"
        preds[localized_anom] = "LOCALIZED_ANOMALY"
        preds[insufficient] = "INSUFFICIENT_EVIDENCE"

        return pd.DataFrame(
            {
                "status": preds,
                "local_anomaly_m": np.round(local_anom, 3),
                "peer_anomaly_m": np.round(peer_anom, 3),
                "local_vs_peer_excess_m": np.round(excess, 3),
                "well_theil_sen_slope_m_per_day": np.round(w_slope, 4),
                "peer_theil_sen_slope_m_per_day": np.round(p_slope, 4),
                "well_mk_p_value": np.round(w_p, 4),
                "peer_mk_p_value": np.round(p_p, 4),
            },
            index=df.index,
        )


def build_seasonal_analysis_frame(window_days: int = 21) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, float]]:
    """Compute Theil-Sen slopes, Mann-Kendall tests, and LOO peer comparisons per well-date."""
    seas_df = pd.read_csv(PROCESSED_DIR / "seasonal_groundwater.csv")
    fp_df = pd.read_csv(PROCESSED_DIR / "well_fingerprint.csv").rename(columns={"observation_date": "date"})
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    events_df = pd.read_csv(EVENTS_DIR / "extraction_recovery_events.csv")

    scn_to_label = dict(zip(events_df["scenario_id"], events_df["event_label"]))
    well_base_map = dict(zip(wells_df["well_id"], wells_df["baseline_resting_water_depth_m"]))

    # Leave-one-out peer average baseline depth per well (strictly static metadata, excluding self)
    peer_base_map: Dict[str, float] = {}
    for _, row in wells_df.iterrows():
        wid = str(row["well_id"])
        reg = str(row["region_id"])
        peers = wells_df[(wells_df["region_id"] == reg) & (wells_df["well_id"] != wid)]
        peer_base_map[wid] = float(peers["baseline_resting_water_depth_m"].mean())

    df = seas_df.merge(
        fp_df[["well_id", "date", "resting_water_level_m", "scenario_id", "feature_quality_flag"]],
        on=["well_id", "date"],
        how="left",
    )
    df["baseline_resting_water_depth_m"] = df["well_id"].map(well_base_map)
    df["peer_baseline_avg_m"] = df["well_id"].map(peer_base_map)
    df["local_anomaly_m"] = df["resting_water_level_m"] - df["baseline_resting_water_depth_m"]
    df["peer_anomaly_m"] = df["nearby_well_average_depth_m"] - df["peer_baseline_avg_m"]
    df["local_vs_peer_excess_m"] = df["local_anomaly_m"] - df["peer_anomaly_m"]
    df["day_event_label"] = df["scenario_id"].map(scn_to_label).fillna("BASELINE_NORMAL")

    df = df.sort_values(["well_id", "date"]).reset_index(drop=True)

    # Compute causal trailing window Theil-Sen slope & Mann-Kendall test per well
    n = len(df)
    w_slopes = np.zeros(n, dtype=float)
    w_mk_z = np.zeros(n, dtype=float)
    w_mk_p = np.ones(n, dtype=float)
    p_slopes = np.zeros(n, dtype=float)
    p_mk_z = np.zeros(n, dtype=float)
    p_mk_p = np.ones(n, dtype=float)
    win_valid = np.zeros(n, dtype=int)

    for _, grp in df.groupby("well_id", sort=False):
        idxs = grp.index.to_numpy()
        wl_arr = grp["resting_water_level_m"].to_numpy(dtype=float)
        peer_arr = grp["nearby_well_average_depth_m"].to_numpy(dtype=float)
        for pos, row_idx in enumerate(idxs):
            s0 = max(0, pos - window_days + 1)
            sub_w = wl_arr[s0 : pos + 1]
            sub_p = peer_arr[s0 : pos + 1]
            win_valid[row_idx] = int(np.sum(~np.isnan(sub_w)))
            w_slopes[row_idx] = safe_theil_sen_slope(sub_w)
            z_w, pw = mann_kendall_test(sub_w)
            w_mk_z[row_idx], w_mk_p[row_idx] = z_w, pw
            p_slopes[row_idx] = safe_theil_sen_slope(sub_p)
            z_p, pp = mann_kendall_test(sub_p)
            p_mk_z[row_idx], p_mk_p[row_idx] = z_p, pp

    df["window_valid_obs"] = win_valid
    df["well_theil_sen_slope"] = w_slopes
    df["well_mk_z"] = w_mk_z
    df["well_mk_p_value"] = w_mk_p
    df["peer_theil_sen_slope"] = p_slopes
    df["peer_mk_z"] = p_mk_z
    df["peer_mk_p_value"] = p_mk_p

    # Ground-truth evaluation reference target (never used as model input!)
    insufficient_gt = (df["window_valid_obs"] < 10) | (df["nearby_well_count"] < 4) | df["resting_water_level_m"].isna()
    reg_dec_gt = (df["regional_decline_indicator"] == "REGIONAL_DECLINE") | (df["day_event_label"] == "REGIONAL_SEASONAL_DECLINE")
    loc_anom_gt = (~reg_dec_gt) & (
        (df["local_vs_peer_excess_m"] >= 1.10)
        | df["day_event_label"].isin(["RAPID_DRAWDOWN", "SLOW_RECOVERY", "EXCESS_AUTHORIZED", "SUSPICIOUS_UNVERIFIED"])
    )
    df["reference_status"] = np.where(
        insufficient_gt,
        "INSUFFICIENT_EVIDENCE",
        np.where(
            reg_dec_gt,
            "POSSIBLE_REGIONAL_DECLINE",
            np.where(loc_anom_gt, "LOCALIZED_ANOMALY", "NO_SIGNIFICANT_REGIONAL_DECLINE"),
        ),
    )
    return df, peer_base_map, well_base_map


def fit_optional_gb_comparison(train_df: pd.DataFrame) -> Pipeline:
    """Fit optional GradientBoostingClassifier on training split for statistical vs ML comparison."""
    feats = GB_COMPARE_NUM_FEATURES + GB_COMPARE_CAT_FEATURES
    assert_no_forbidden_features(feats, task_name="seasonal_gb_comparison")
    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), GB_COMPARE_NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), GB_COMPARE_CAT_FEATURES),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", prep),
            ("clf", GradientBoostingClassifier(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=DEFAULT_SEED)),
        ]
    )
    pipe.fit(train_df[feats], train_df["reference_status"])
    return pipe


def train_seasonal_model(save_artifacts: bool = True) -> Dict[str, object]:
    """Calibrate statistical thresholds on training split only and save seasonal artifacts."""
    df, peer_base_map, well_base_map = build_seasonal_analysis_frame(window_days=21)
    tr_m, va_m, _ = make_chronological_masks(df["date"])
    train_df = df.loc[tr_m].copy()

    # Calibrate dry-season 30-day rainfall reference quantile strictly on training data
    dry_rain_q = float(np.quantile(train_df["cumulative_30_day_rainfall_mm"].dropna(), 0.55))

    analyzer = SeasonalRegionalAnalyzer(
        peer_baseline_by_well=peer_base_map,
        well_baseline_depth=well_base_map,
        min_window_obs=10,
        min_peer_wells=4,
        local_excess_threshold_m=1.10,
        regional_anomaly_threshold_m=1.25,
        dry_30d_rainfall_mm=dry_rain_q,
        mk_alpha=0.05,
    )

    gb_comparison = fit_optional_gb_comparison(train_df)

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "analyzer": analyzer,
                "gb_comparison_pipeline": gb_comparison,
                "version": MODEL_VERSION,
                "features": analyzer.features,
                "target_definition": analyzer.target_definition,
                "preprocessing_requirements": analyzer.preprocessing_requirements,
            },
            MODELS_DIR / "seasonal_model.pkl",
        )
        cfg = {
            "version": MODEL_VERSION,
            "min_window_obs": analyzer.min_window_obs,
            "min_peer_wells": analyzer.min_peer_wells,
            "local_excess_threshold_m": analyzer.local_excess_threshold_m,
            "regional_anomaly_threshold_m": analyzer.regional_anomaly_threshold_m,
            "dry_30d_rainfall_mm": round(dry_rain_q, 2),
            "mk_alpha": analyzer.mk_alpha,
            "outputs": SEASONAL_OUTPUT_CLASSES,
            "peer_baseline_by_well": {k: round(v, 3) for k, v in peer_base_map.items()},
        }
        (MODELS_DIR / "seasonal_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    return {
        "model": "Model_D_Seasonal_Regional_Analysis",
        "version": MODEL_VERSION,
        "train_rows": int(tr_m.sum()),
        "val_rows": int(va_m.sum()),
        "dry_30d_rainfall_mm": round(dry_rain_q, 2),
        "outputs": SEASONAL_OUTPUT_CLASSES,
    }


if __name__ == "__main__":
    print(json.dumps(train_seasonal_model(save_artifacts=True), indent=2))
