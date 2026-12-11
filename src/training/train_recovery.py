"""Model C: Post-pumping groundwater recovery time prediction for AQUATRACE.

Primary algorithm: Three separate GradientBoostingRegressor models with
quantile loss (10th, 50th, 90th percentiles) using log1p target transformation.
Comparison algorithms: RandomForestRegressor and a physics-inspired
exponential recovery baseline.

Strictly uses only information available at pump shutdown (excludes
recovery_time_min, recovery_rate_m_per_hour, and all post-shutdown readings).
Predicts the defined 90% short-term post-pumping water-level recovery metric,
NOT long-term aquifer recharge.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import DEFAULT_SEED, EVENTS_DIR, METADATA_DIR, MODELS_DIR, PROCESSED_DIR, RECOVERY_THRESHOLD_FRACTION
from src.evaluation.leakage_checks import assert_no_forbidden_features, make_chronological_masks

MODEL_VERSION = "1.0.0"

# Strictly shutdown-time features (zero post-shutdown measurements; no recovery_rate_m_per_hour)
RECOVERY_NUM_FEATURES = [
    "pump_duration_min",
    "pre_pumping_resting_level_m",
    "maximum_drawdown_m",
    "drawdown_rate_m_per_hour",
    "event_start_hour",
    "baseline_resting_water_depth_m",
    "well_depth_m",
    "typical_recovery_rate_m_per_hour",
    "local_resting_offset_m",
    "depth_at_stop_est_m",
    "physics_time_estimate_min",
    "rolling_7_day_rainfall_mm",
    "cumulative_30_day_rainfall_mm",
    "regional_groundwater_trend_m",
    "nearby_well_average_depth_m",
]
RECOVERY_CAT_FEATURES = ["aquifer_type", "seasonal_period"]
RECOVERY_ALL_FEATURES = RECOVERY_NUM_FEATURES + RECOVERY_CAT_FEATURES


class PhysicsRecoveryBaseline:
    """1-parameter physics-inspired exponential recovery baseline calibrated on training data."""

    def __init__(self, scale_factor: float = 1.0) -> None:
        self.scale_factor = float(scale_factor)

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "PhysicsRecoveryBaseline":
        raw = np.maximum(1.0, df["physics_time_estimate_min"].fillna(df["physics_time_estimate_min"].median()).to_numpy(dtype=float))
        ratios = y.to_numpy(dtype=float) / raw
        self.scale_factor = float(np.median(ratios))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raw = np.maximum(1.0, df["physics_time_estimate_min"].fillna(60.0).to_numpy(dtype=float))
        return np.maximum(0.0, self.scale_factor * raw)


class RecoveryQuantileBundle:
    """Bundle wrapping q10, q50, q90 GradientBoostingRegressor models + RF/physics baselines."""

    def __init__(
        self,
        q10_pipeline: Pipeline,
        q50_pipeline: Pipeline,
        q90_pipeline: Pipeline,
        rf_pipeline: Pipeline,
        physics_baseline: PhysicsRecoveryBaseline,
        features: List[str],
        use_log1p: bool = True,
        recovery_threshold_fraction: float = RECOVERY_THRESHOLD_FRACTION,
        version: str = MODEL_VERSION,
    ) -> None:
        self.q10_pipeline = q10_pipeline
        self.q50_pipeline = q50_pipeline
        self.q90_pipeline = q90_pipeline
        self.rf_pipeline = rf_pipeline
        self.physics_baseline = physics_baseline
        self.features = list(features)
        self.use_log1p = bool(use_log1p)
        self.recovery_threshold_fraction = float(recovery_threshold_fraction)
        self.version = version
        self.target_definition = (
            f"Minutes after pump shutdown to recover {int(recovery_threshold_fraction * 100)}% of "
            "maximum_drawdown_m (short-term post-pumping head equilibration, NOT long-term aquifer recharge)."
        )
        self.preprocessing_requirements = (
            "ColumnTransformer(median imputation for numeric, most_frequent + OneHotEncoder for categorical); "
            "log1p target transform inverted via expm1 and clamped >= 0."
        )

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        for col in self.features:
            if col not in work.columns:
                work[col] = np.nan
        return work[self.features]

    def _invert(self, preds: np.ndarray) -> np.ndarray:
        vals = np.expm1(preds) if self.use_log1p else preds
        return np.maximum(0.0, vals)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return nonnegative lower (q10), median (q50), and upper (q90) recovery time estimates."""
        X = self._align_features(df)
        raw_10 = self._invert(self.q10_pipeline.predict(X))
        raw_50 = self._invert(self.q50_pipeline.predict(X))
        raw_90 = self._invert(self.q90_pipeline.predict(X))

        # Enforce quantile ordering cleanly: 0 <= lower <= predicted <= upper
        stacked = np.sort(np.vstack([raw_10, raw_50, raw_90]), axis=0)
        return pd.DataFrame(
            {
                "predicted_recovery_time_min": np.round(stacked[1], 2),
                "lower_recovery_time_min": np.round(stacked[0], 2),
                "upper_recovery_time_min": np.round(stacked[2], 2),
            },
            index=df.index,
        )


def build_recovery_dataframe() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load events merged with shutdown-time features; return (complete_df, censored_df)."""
    events_df = pd.read_csv(EVENTS_DIR / "extraction_recovery_events.csv")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    seas_df = pd.read_csv(PROCESSED_DIR / "seasonal_groundwater.csv")

    df = events_df.copy()
    df["date"] = df["event_start_time"].str.slice(0, 10)
    # 1-day causal lag for peer/seasonal context so no future intra-day peer values leak
    ev_dt = pd.to_datetime(df["date"])
    prior_dt = (ev_dt - pd.Timedelta(days=1)).clip(lower=pd.Timestamp("2025-01-01"))
    df["context_date"] = prior_dt.dt.strftime("%Y-%m-%d")
    df["event_start_hour"] = pd.to_datetime(df["event_start_time"]).dt.hour

    df = df.merge(
        wells_df[
            [
                "well_id",
                "aquifer_type",
                "baseline_resting_water_depth_m",
                "well_depth_m",
                "typical_recovery_rate_m_per_hour",
            ]
        ],
        on="well_id",
        how="left",
    ).merge(
        seas_df[
            [
                "well_id",
                "date",
                "seasonal_period",
                "rolling_7_day_rainfall_mm",
                "cumulative_30_day_rainfall_mm",
                "regional_groundwater_trend_m",
                "nearby_well_average_depth_m",
            ]
        ].rename(columns={"date": "context_date"}),
        on=["well_id", "context_date"],
        how="left",
    )

    df["local_resting_offset_m"] = df["pre_pumping_resting_level_m"] - df["baseline_resting_water_depth_m"]
    df["depth_at_stop_est_m"] = df["pre_pumping_resting_level_m"] + df["maximum_drawdown_m"]
    # Physics-inspired 90% exponential recovery scale: -ln(0.10) * (drawdown / typical_rate_hr) * 60 / 2
    df["physics_time_estimate_min"] = (
        (df["maximum_drawdown_m"] / np.maximum(0.3, df["typical_recovery_rate_m_per_hour"])) * 60.0
    )

    complete_mask = (
        (df["event_quality"] == "COMPLETE")
        & df["recovery_time_min"].notna()
        & (df["maximum_drawdown_m"] >= 0.5)
    )
    complete_df = df.loc[complete_mask].sort_values(["event_start_time", "well_id"]).reset_index(drop=True)
    censored_df = df.loc[~complete_mask].sort_values(["event_start_time", "well_id"]).reset_index(drop=True)
    return complete_df, censored_df


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), RECOVERY_NUM_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                RECOVERY_CAT_FEATURES,
            ),
        ]
    )


def fit_recovery_bundle(train_df: pd.DataFrame, use_log1p: bool = True) -> RecoveryQuantileBundle:
    """Fit q10, q50, q90 GradientBoostingRegressor + RandomForest + Physics baseline on train_df."""
    assert_no_forbidden_features(
        RECOVERY_ALL_FEATURES,
        task_name="recovery_model",
        forbid_post_event_recovery=True,
    )
    X_train = train_df[RECOVERY_ALL_FEATURES]
    y_raw = train_df["recovery_time_min"].to_numpy(dtype=float)
    y_fit = np.log1p(y_raw) if use_log1p else y_raw

    def _fit_gbr_quantile(alpha: float) -> Pipeline:
        pipe = Pipeline(
            [
                ("prep", _make_preprocessor()),
                (
                    "reg",
                    GradientBoostingRegressor(
                        loss="quantile",
                        alpha=alpha,
                        n_estimators=220,
                        max_depth=4,
                        learning_rate=0.05,
                        min_samples_leaf=12,
                        subsample=0.85,
                        random_state=DEFAULT_SEED,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_fit)
        return pipe

    q10_pipe = _fit_gbr_quantile(0.10)
    q50_pipe = _fit_gbr_quantile(0.50)
    q90_pipe = _fit_gbr_quantile(0.90)

    rf_pipe = Pipeline(
        [
            ("prep", _make_preprocessor()),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=250,
                    max_depth=12,
                    min_samples_leaf=4,
                    random_state=DEFAULT_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_raw)

    physics = PhysicsRecoveryBaseline().fit(train_df, train_df["recovery_time_min"])

    return RecoveryQuantileBundle(
        q10_pipeline=q10_pipe,
        q50_pipeline=q50_pipe,
        q90_pipeline=q90_pipe,
        rf_pipeline=rf_pipe,
        physics_baseline=physics,
        features=RECOVERY_ALL_FEATURES,
        use_log1p=use_log1p,
    )


def train_recovery_model(save_artifacts: bool = True) -> Dict[str, object]:
    """Justify log1p transform on training CV, train final Model C bundle, and save artifact."""
    complete_df, censored_df = build_recovery_dataframe()
    tr_m, va_m, _ = make_chronological_masks(complete_df["date"])
    train_df = complete_df.loc[tr_m | va_m].copy()  # Keep Nov-Dec completely untouched!

    # Compare raw vs log1p target on training-only GroupKFold (by well_id) to justify log1p
    X_cv = train_df[RECOVERY_ALL_FEATURES]
    y_cv = train_df["recovery_time_min"].to_numpy(dtype=float)
    groups_cv = train_df["well_id"].to_numpy()
    gkf = GroupKFold(n_splits=3)

    raw_maes, log_maes = [], []
    for tr_i, va_i in gkf.split(X_cv, y_cv, groups_cv):
        p_raw = Pipeline([("prep", _make_preprocessor()), ("reg", GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=180, max_depth=4, learning_rate=0.05, random_state=DEFAULT_SEED))])
        p_raw.fit(X_cv.iloc[tr_i], y_cv[tr_i])
        raw_maes.append(float(np.mean(np.abs(y_cv[va_i] - np.maximum(0.0, p_raw.predict(X_cv.iloc[va_i]))))))

        p_log = Pipeline([("prep", _make_preprocessor()), ("reg", GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=180, max_depth=4, learning_rate=0.05, random_state=DEFAULT_SEED))])
        p_log.fit(X_cv.iloc[tr_i], np.log1p(y_cv[tr_i]))
        pred_log = np.maximum(0.0, np.expm1(p_log.predict(X_cv.iloc[va_i])))
        log_maes.append(float(np.mean(np.abs(y_cv[va_i] - pred_log))))

    use_log1p = float(np.mean(log_maes)) <= float(np.mean(raw_maes)) + 0.5
    bundle = fit_recovery_bundle(train_df, use_log1p=use_log1p)

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODELS_DIR / "recovery_model.pkl")

    return {
        "model": "Model_C_Groundwater_Recovery_Prediction",
        "version": MODEL_VERSION,
        "complete_events_total": int(len(complete_df)),
        "censored_or_invalid_events_excluded": int(len(censored_df)),
        "train_val_rows_used": int(len(train_df)),
        "train_cv_mae_raw_min": round(float(np.mean(raw_maes)), 3),
        "train_cv_mae_log1p_min": round(float(np.mean(log_maes)), 3),
        "selected_log1p_transform": bool(use_log1p),
        "recovery_definition": f"{int(RECOVERY_THRESHOLD_FRACTION * 100)}% of maximum_drawdown_m recovered",
    }


if __name__ == "__main__":
    print(json.dumps(train_recovery_model(save_artifacts=True), indent=2))
