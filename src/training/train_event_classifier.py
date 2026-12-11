"""Model B: Extraction event classification for AQUATRACE.

Primary algorithm: HistGradientBoostingClassifier (tuned on training split,
probability-calibrated on validation split).
Comparison algorithm: RandomForestClassifier (+ LogisticRegression/Dummy baselines).

Strictly excludes event_id, scenario_id, event_label, target-derived fields,
future observations, and ALL post-event recovery measurements.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DEFAULT_SEED, EVENTS_DIR, METADATA_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DIR
from src.evaluation.leakage_checks import assert_no_forbidden_features, make_chronological_masks

MODEL_VERSION = "1.0.0"

# Strictly prediction-time features (available at pump shutdown; NO post-event recovery fields)
EVENT_NUM_FEATURES = [
    "pump_duration_min",
    "authorized_volume_litres",
    "actual_volume_litres",
    "has_actual_volume",
    "volume_over_authorized_ratio",
    "pre_pumping_resting_level_m",
    "maximum_drawdown_m",
    "drawdown_rate_m_per_hour",
    "event_start_hour",
    "rel_resting_offset_m",
    "rel_drawdown_ratio",
    "rel_duration_ratio",
    "event_mean_pump_current_a",
    "event_pump_on_fraction",
    "event_sensor_ok_fraction",
    "current_vs_nominal_ratio",
    "regional_groundwater_trend_m",
    "local_minus_peer_depth_m",
    "rolling_7_day_rainfall_mm",
    "cumulative_30_day_rainfall_mm",
]
EVENT_CAT_FEATURES = ["aquifer_type", "seasonal_period", "regional_decline_indicator"]
EVENT_ALL_FEATURES = EVENT_NUM_FEATURES + EVENT_CAT_FEATURES


class EventClassifierBundle:
    """Calibrated multi-class extraction event classifier with confidence abstention."""

    def __init__(
        self,
        calibrated_model: CalibratedClassifierCV,
        uncalibrated_pipeline: Pipeline,
        rf_pipeline: Pipeline,
        features: List[str],
        labels: List[str],
        confidence_threshold: float = 0.42,
        include_auth_status: bool = False,
        version: str = MODEL_VERSION,
    ) -> None:
        self.calibrated_model = calibrated_model
        self.uncalibrated_pipeline = uncalibrated_pipeline
        self.rf_pipeline = rf_pipeline
        self.features = list(features)
        self.labels = list(labels)
        self.confidence_threshold = float(confidence_threshold)
        self.include_auth_status = bool(include_auth_status)
        self.version = version
        self.target_definition = (
            "8-class synthetic extraction scenario label with INSUFFICIENT_EVIDENCE abstention "
            "when calibrated max probability < confidence_threshold. Does NOT equate unusual "
            "behaviour with proven illegal extraction."
        )
        self.preprocessing_requirements = (
            "ColumnTransformer(median imputation for numeric, most_frequent + OneHotEncoder for categorical); "
            "excludes all post-event recovery measurements and future observations."
        )

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        for col in self.features:
            if col not in work.columns:
                work[col] = np.nan
        return work[self.features]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._align_features(df)
        return self.calibrated_model.predict_proba(X)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict event category or INSUFFICIENT_EVIDENCE with calibrated confidence."""
        X = self._align_features(df)
        probs = self.calibrated_model.predict_proba(X)
        classes = np.asarray(self.calibrated_model.classes_)
        best_idx = np.argmax(probs, axis=1)
        raw_labels = classes[best_idx].astype(object)
        confidences = np.max(probs, axis=1)

        # Also abstain if almost all core physical/telemetry inputs are missing
        core_check_cols = [c for c in ("pump_duration_min", "maximum_drawdown_m", "event_mean_pump_current_a") if c in X.columns]
        all_core_missing = X[core_check_cols].isna().all(axis=1).to_numpy() if core_check_cols else np.zeros(len(X), dtype=bool)
        abstained = (confidences < self.confidence_threshold) | all_core_missing
        final_labels = np.where(abstained, "INSUFFICIENT_EVIDENCE", raw_labels)

        out = pd.DataFrame(
            {
                "predicted_label": final_labels,
                "raw_predicted_label": raw_labels,
                "confidence": np.round(confidences, 4),
                "abstained": abstained,
            },
            index=df.index,
        )
        for j, cls in enumerate(classes):
            out[f"prob_{cls}"] = np.round(probs[:, j], 4)
        return out


def _extract_in_event_telemetry(events_df: pd.DataFrame, mon_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly in-event [start, end] raw telemetry stats (no post-shutdown readings)."""
    origin_ts = pd.Timestamp("2025-01-01T00:00:00+05:30")
    mon_by_well: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for wid, wdf in mon_df.groupby("well_id", sort=False):
        wdf = wdf.sort_values("timestamp")
        t_min = ((pd.to_datetime(wdf["timestamp"]) - origin_ts).dt.total_seconds() / 60.0).to_numpy(dtype=float)
        curr = wdf["pump_current_a"].to_numpy(dtype=float)
        on_flag = (wdf["pump_status"] == "ON").to_numpy(dtype=float)
        ok_flag = (wdf["sensor_status"] == "OK").to_numpy(dtype=float)
        mon_by_well[str(wid)] = (t_min, curr, on_flag, ok_flag)

    s_mins = ((pd.to_datetime(events_df["event_start_time"]) - origin_ts).dt.total_seconds() / 60.0).to_numpy(dtype=float)
    e_mins = ((pd.to_datetime(events_df["event_end_time"]) - origin_ts).dt.total_seconds() / 60.0).to_numpy(dtype=float)

    rows = []
    for idx in range(len(events_df)):
        wid = str(events_df["well_id"].iloc[idx])
        t_arr, curr_arr, on_arr, ok_arr = mon_by_well[wid]
        i0 = int(np.searchsorted(t_arr, s_mins[idx], side="left"))
        i1 = int(np.searchsorted(t_arr, e_mins[idx], side="left"))
        if i1 > i0:
            rows.append(
                {
                    "event_mean_pump_current_a": round(float(np.mean(curr_arr[i0:i1])), 3),
                    "event_pump_on_fraction": round(float(np.mean(on_arr[i0:i1])), 3),
                    "event_sensor_ok_fraction": round(float(np.mean(ok_arr[i0:i1])), 3),
                }
            )
        else:
            rows.append(
                {
                    "event_mean_pump_current_a": np.nan,
                    "event_pump_on_fraction": np.nan,
                    "event_sensor_ok_fraction": np.nan,
                }
            )
    return pd.DataFrame(rows, index=events_df.index)


def build_event_feature_frame() -> pd.DataFrame:
    """Assemble strictly prediction-time features (zero post-event recovery or future leakage)."""
    events_df = pd.read_csv(EVENTS_DIR / "extraction_recovery_events.csv")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    seas_df = pd.read_csv(PROCESSED_DIR / "seasonal_groundwater.csv")
    mon_df = pd.read_csv(RAW_DIR / "well_monitoring.csv", usecols=["timestamp", "well_id", "pump_status", "pump_current_a", "sensor_status"])

    tel_stats = _extract_in_event_telemetry(events_df, mon_df)
    df = pd.concat([events_df, tel_stats], axis=1)
    df["date"] = df["event_start_time"].str.slice(0, 10)
    # Causal 1-day lagged seasonal context so intra-day future peer readings are never used
    ev_dt = pd.to_datetime(df["date"])
    prior_dt = (ev_dt - pd.Timedelta(days=1)).clip(lower=pd.Timestamp("2025-01-01"))
    df["context_date"] = prior_dt.dt.strftime("%Y-%m-%d")
    df["event_start_hour"] = pd.to_datetime(df["event_start_time"]).dt.hour

    w_cols = wells_df[
        [
            "well_id",
            "aquifer_type",
            "baseline_resting_water_depth_m",
            "normal_drawdown_min_m",
            "normal_drawdown_max_m",
            "normal_pump_duration_min",
            "nominal_pump_current_a",
        ]
    ].copy()
    w_cols["normal_dd_mid_m"] = 0.5 * (w_cols["normal_drawdown_min_m"] + w_cols["normal_drawdown_max_m"])
    df = df.merge(w_cols, on="well_id", how="left")

    seas_ctx = seas_df[
        [
            "well_id",
            "date",
            "seasonal_period",
            "rolling_7_day_rainfall_mm",
            "cumulative_30_day_rainfall_mm",
            "regional_groundwater_trend_m",
            "nearby_well_average_depth_m",
            "regional_decline_indicator",
        ]
    ].rename(columns={"date": "context_date"})
    df = df.merge(seas_ctx, on=["well_id", "context_date"], how="left")

    df["has_actual_volume"] = df["actual_volume_litres"].notna().astype(int)
    df["volume_over_authorized_ratio"] = np.where(
        df["actual_volume_litres"].notna() & (df["authorized_volume_litres"] > 0),
        df["actual_volume_litres"] / df["authorized_volume_litres"],
        np.nan,
    )
    df["rel_resting_offset_m"] = df["pre_pumping_resting_level_m"] - df["baseline_resting_water_depth_m"]
    df["rel_drawdown_ratio"] = df["maximum_drawdown_m"] / np.maximum(0.5, df["normal_dd_mid_m"])
    df["rel_duration_ratio"] = df["pump_duration_min"] / np.maximum(15.0, df["normal_pump_duration_min"])
    df["current_vs_nominal_ratio"] = df["event_mean_pump_current_a"] / np.maximum(1.0, df["nominal_pump_current_a"])
    df["local_minus_peer_depth_m"] = df["pre_pumping_resting_level_m"] - df["nearby_well_average_depth_m"]

    return df


def make_event_preprocessor(
    num_cols: List[str],
    cat_cols: List[str],
    scale_num: bool = False,
) -> ColumnTransformer:
    """Create preprocessing pipeline fit strictly on training folds."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def fit_tuned_calibrated_classifiers(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    num_cols: List[str],
    cat_cols: List[str],
    allow_auth_status: bool = False,
) -> Dict[str, object]:
    """Tune HistGradientBoosting & RandomForest on train split only, calibrate on val split."""
    feat_cols = num_cols + cat_cols
    assert_no_forbidden_features(
        feat_cols,
        task_name="event_classifier",
        allow_auth_status=allow_auth_status,
        forbid_post_event_recovery=True,
    )

    X_train = df.loc[tr_mask, feat_cols]
    y_train = df.loc[tr_mask, "event_label"]
    groups_train = df.loc[tr_mask, "well_id"]
    X_val = df.loc[va_mask, feat_cols]
    y_val = df.loc[va_mask, "event_label"]

    cv = StratifiedGroupKFold(n_splits=3)

    # 1. Primary: HistGradientBoostingClassifier tuned strictly on X_train
    hgb_pipe = Pipeline(
        [
            ("prep", make_event_preprocessor(num_cols, cat_cols, scale_num=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    random_state=DEFAULT_SEED,
                ),
            ),
        ]
    )
    hgb_grid = {
        "clf__max_iter": [120, 180],
        "clf__max_depth": [4, 6],
        "clf__learning_rate": [0.05, 0.08],
        "clf__min_samples_leaf": [15, 25],
    }
    hgb_search = GridSearchCV(hgb_pipe, hgb_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    hgb_search.fit(X_train, y_train, groups=groups_train)
    best_hgb = hgb_search.best_estimator_

    # 2. Comparison: RandomForestClassifier tuned strictly on X_train
    rf_pipe = Pipeline(
        [
            ("prep", make_event_preprocessor(num_cols, cat_cols, scale_num=False)),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced_subsample",
                    random_state=DEFAULT_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [10, 14],
        "clf__min_samples_leaf": [2, 5],
    }
    rf_search = GridSearchCV(rf_pipe, rf_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    rf_search.fit(X_train, y_train, groups=groups_train)
    best_rf = rf_search.best_estimator_

    # 3. Calibrate HGB probabilities strictly on validation split (never touching test!)
    calibrated_hgb = CalibratedClassifierCV(FrozenEstimator(best_hgb), method="sigmoid")
    calibrated_hgb.fit(X_val, y_val)

    calibrated_rf = CalibratedClassifierCV(FrozenEstimator(best_rf), method="sigmoid")
    calibrated_rf.fit(X_val, y_val)

    labels = sorted(y_train.unique().tolist())
    bundle = EventClassifierBundle(
        calibrated_model=calibrated_hgb,
        uncalibrated_pipeline=best_hgb,
        rf_pipeline=best_rf,
        features=feat_cols,
        labels=labels,
        confidence_threshold=0.42,
        include_auth_status=allow_auth_status,
    )
    return {
        "bundle": bundle,
        "calibrated_rf": calibrated_rf,
        "hgb_best_params": hgb_search.best_params_,
        "hgb_cv_macro_f1": round(float(hgb_search.best_score_), 4),
        "rf_best_params": rf_search.best_params_,
        "rf_cv_macro_f1": round(float(rf_search.best_score_), 4),
    }


def train_event_classifier_model(save_artifacts: bool = True) -> Dict[str, object]:
    """Train Model B (without authorization status) and save models/event_classifier.pkl."""
    df = build_event_feature_frame()
    tr_m, va_m, _ = make_chronological_masks(df["date"])

    fitted = fit_tuned_calibrated_classifiers(
        df=df,
        tr_mask=tr_m,
        va_mask=va_m,
        num_cols=EVENT_NUM_FEATURES,
        cat_cols=EVENT_CAT_FEATURES,
        allow_auth_status=False,
    )

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted["bundle"], MODELS_DIR / "event_classifier.pkl")

    return {
        "model": "Model_B_Extraction_Event_Classification",
        "version": MODEL_VERSION,
        "class_distribution": df["event_label"].value_counts().to_dict(),
        "train_rows": int(tr_m.sum()),
        "val_rows": int(va_m.sum()),
        "hgb_best_params": fitted["hgb_best_params"],
        "hgb_train_cv_macro_f1": fitted["hgb_cv_macro_f1"],
        "rf_best_params": fitted["rf_best_params"],
        "rf_train_cv_macro_f1": fitted["rf_cv_macro_f1"],
    }


if __name__ == "__main__":
    print(json.dumps(train_event_classifier_model(save_artifacts=True), indent=2))
