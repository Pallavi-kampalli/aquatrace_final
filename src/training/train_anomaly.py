"""Model A: Per-well behavioral fingerprint anomaly detection for AQUATRACE.

Primary algorithm: Isolation Forest trained on per-well Median/MAD-normalized
normal operating fingerprints.
Supporting baseline: Per-well Median/MAD statistical anomaly detector.

Supports explicit calibration for previously unseen borewells and outputs
NORMAL, ANOMALOUS, or INSUFFICIENT_BASELINE.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_SEED, EVENTS_DIR, METADATA_DIR, MODELS_DIR, PROCESSED_DIR
from src.evaluation.leakage_checks import (
    assert_no_forbidden_features,
    get_leave_region_out_holdout,
    get_leave_wells_out_holdout,
    make_chronological_masks,
)

MODEL_VERSION = "1.0.0"
MIN_BASELINE_DAYS = 15

ANOMALY_FEATURES = [
    "resting_water_level_m",
    "resting_level_variability_m",
    "drawdown_m",
    "maximum_drawdown_m",
    "drawdown_rate_m_per_hour",
    "recovery_rate_m_per_hour",
    "pump_duration_min",
    "pumping_sessions_per_day",
    "average_pump_current_a",
    "water_level_variability_m",
]

FEATURE_MAD_FLOORS = {
    "resting_water_level_m": 0.25,
    "resting_level_variability_m": 0.05,
    "drawdown_m": 0.25,
    "maximum_drawdown_m": 0.25,
    "drawdown_rate_m_per_hour": 0.30,
    "recovery_rate_m_per_hour": 0.25,
    "pump_duration_min": 8.0,
    "pumping_sessions_per_day": 0.35,
    "average_pump_current_a": 0.25,
    "water_level_variability_m": 0.10,
}

ANOMALY_EVENT_LABELS = {
    "EXCESS_AUTHORIZED",
    "SUSPICIOUS_UNVERIFIED",
    "RAPID_DRAWDOWN",
    "SLOW_RECOVERY",
    "SENSOR_FAULT",
    "PUMP_STATUS_MISMATCH",
}


def compute_well_median_mad(
    well_df: pd.DataFrame,
    features: List[str] = ANOMALY_FEATURES,
) -> Dict[str, object]:
    """Compute per-well Median and scaled MAD baseline statistics from normal observations."""
    n_obs = int(len(well_df))
    medians: Dict[str, float] = {}
    mads: Dict[str, float] = {}
    for col in features:
        vals = pd.to_numeric(well_df[col], errors="coerce").dropna() if col in well_df.columns else pd.Series(dtype=float)
        if len(vals) >= 3:
            med = float(np.median(vals))
            mad = float(1.4826 * np.median(np.abs(vals - med)))
            floor = FEATURE_MAD_FLOORS.get(col, 0.15)
            medians[col] = round(med, 5)
            mads[col] = round(max(mad, floor), 5)
        else:
            medians[col] = float("nan")
            mads[col] = FEATURE_MAD_FLOORS.get(col, 0.15)
    return {
        "n_obs": n_obs,
        "sufficient": n_obs >= MIN_BASELINE_DAYS,
        "medians": medians,
        "mads": mads,
    }


class WellAnomalyDetector:
    """Per-well Median/MAD-normalized Isolation Forest + MAD statistical baseline detector."""

    def __init__(
        self,
        iforest_pipeline: Pipeline,
        well_baselines: Dict[str, Dict[str, object]],
        iforest_threshold: float,
        mad_threshold: float,
        features: List[str] = ANOMALY_FEATURES,
        min_baseline_days: int = MIN_BASELINE_DAYS,
        version: str = MODEL_VERSION,
    ) -> None:
        self.iforest_pipeline = iforest_pipeline
        self.well_baselines = well_baselines
        self.iforest_threshold = float(iforest_threshold)
        self.mad_threshold = float(mad_threshold)
        self.features = list(features)
        self.min_baseline_days = int(min_baseline_days)
        self.version = version
        self.target_definition = (
            "Per-well behavioral anomaly status (NORMAL, ANOMALOUS, INSUFFICIENT_BASELINE) "
            "using held-out normal alert calibration."
        )
        self.preprocessing_requirements = (
            "Requires per-well Median/MAD normalization against models/well_baselines.json "
            "and SimpleImputer(strategy='constant', fill_value=0.0) before IsolationForest."
        )

    def calibrate_well(self, well_id: str, normal_obs_df: pd.DataFrame) -> Dict[str, object]:
        """Explicit calibration procedure for a previously unseen borewell using normal days."""
        baseline = compute_well_median_mad(normal_obs_df, self.features)
        baseline["sufficient"] = baseline["n_obs"] >= self.min_baseline_days
        self.well_baselines[str(well_id)] = baseline
        return baseline

    def _normalize_frame(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize query rows against each well's individual Median/MAD baseline."""
        n = len(df)
        z_mat = np.full((n, len(self.features)), np.nan, dtype=float)
        sufficient_mask = np.zeros(n, dtype=bool)
        mad_scores = np.full(n, np.nan, dtype=float)

        wids = df["well_id"].astype(str).to_numpy()
        feat_arrays = {
            c: (pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) if c in df.columns else np.full(n, np.nan))
            for c in self.features
        }

        for i in range(n):
            wid = wids[i]
            b = self.well_baselines.get(wid)
            if b is None or not b.get("sufficient", False):
                continue
            meds = b["medians"]
            mads = b["mads"]
            row_z = np.full(len(self.features), np.nan, dtype=float)
            valid_count = 0
            for j, col in enumerate(self.features):
                val = feat_arrays[col][i]
                med = meds.get(col, np.nan)
                mad = mads.get(col, 1.0)
                if not np.isnan(val) and not np.isnan(med) and mad > 0:
                    row_z[j] = float(np.clip((val - med) / mad, -12.0, 12.0))
                    valid_count += 1
            if valid_count >= 2:
                sufficient_mask[i] = True
                z_mat[i] = row_z
                valid_z = row_z[~np.isnan(row_z)]
                mad_scores[i] = float(np.sqrt(np.mean(valid_z ** 2)))

        return z_mat, mad_scores, sufficient_mask

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict NORMAL, ANOMALOUS, or INSUFFICIENT_BASELINE with continuous scores."""
        z_mat, mad_scores, sufficient_mask = self._normalize_frame(df)
        n = len(df)
        iso_scores = np.full(n, np.nan, dtype=float)
        status = np.full(n, "INSUFFICIENT_BASELINE", dtype=object)
        mad_status = np.full(n, "INSUFFICIENT_BASELINE", dtype=object)

        if sufficient_mask.any():
            z_df = pd.DataFrame(z_mat[sufficient_mask], columns=self.features)
            scores_valid = -self.iforest_pipeline.decision_function(z_df)
            iso_scores[sufficient_mask] = scores_valid
            status[sufficient_mask] = np.where(
                scores_valid >= self.iforest_threshold, "ANOMALOUS", "NORMAL"
            )
            mad_status[sufficient_mask] = np.where(
                mad_scores[sufficient_mask] >= self.mad_threshold, "ANOMALOUS", "NORMAL"
            )

        return pd.DataFrame(
            {
                "well_id": df["well_id"].astype(str).to_numpy(),
                "status": status,
                "anomaly_score": np.round(iso_scores, 5),
                "mad_score": np.round(mad_scores, 5),
                "mad_status": mad_status,
                "threshold": self.iforest_threshold,
                "mad_threshold": self.mad_threshold,
            },
            index=df.index,
        )


def _fit_detector_on_subset(
    train_norm_df: pd.DataFrame,
    val_norm_df: pd.DataFrame,
    alert_quantile: float = 0.95,
) -> WellAnomalyDetector:
    """Fit per-well Median/MAD baselines, IsolationForest, and held-out normal thresholds."""
    well_baselines: Dict[str, Dict[str, object]] = {}
    for wid, g in train_norm_df.groupby("well_id", sort=True):
        well_baselines[str(wid)] = compute_well_median_mad(g, ANOMALY_FEATURES)

    # Build normalized matrix strictly from training normal observations
    temp_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            (
                "iforest",
                IsolationForest(
                    n_estimators=250,
                    max_samples=min(1024, max(64, len(train_norm_df))),
                    contamination=0.03,
                    random_state=DEFAULT_SEED,
                ),
            ),
        ]
    )
    dummy_det = WellAnomalyDetector(
        iforest_pipeline=temp_pipe,
        well_baselines=well_baselines,
        iforest_threshold=0.0,
        mad_threshold=2.5,
    )
    z_train, _, suff_tr = dummy_det._normalize_frame(train_norm_df)
    z_train_df = pd.DataFrame(z_train[suff_tr], columns=ANOMALY_FEATURES)
    temp_pipe.fit(z_train_df)

    # Calibrate alert thresholds strictly on held-out normal observations (Val Sep-Oct)
    z_val, mad_val, suff_va = dummy_det._normalize_frame(val_norm_df)
    if suff_va.sum() >= 20:
        val_iso_scores = -temp_pipe.decision_function(pd.DataFrame(z_val[suff_va], columns=ANOMALY_FEATURES))
        val_mad_scores = mad_val[suff_va]
        iso_thresh = float(np.quantile(val_iso_scores, alert_quantile))
        mad_thresh = float(np.quantile(val_mad_scores, alert_quantile))
    else:
        tr_iso_scores = -temp_pipe.decision_function(z_train_df)
        iso_thresh = float(np.quantile(tr_iso_scores, alert_quantile))
        mad_thresh = 2.5

    return WellAnomalyDetector(
        iforest_pipeline=temp_pipe,
        well_baselines=well_baselines,
        iforest_threshold=iso_thresh,
        mad_threshold=mad_thresh,
    )


def prepare_anomaly_dataframe() -> pd.DataFrame:
    """Load daily fingerprints merged with ground-truth event labels (for evaluation only)."""
    fp_df = pd.read_csv(PROCESSED_DIR / "well_fingerprint.csv")
    events_df = pd.read_csv(EVENTS_DIR / "extraction_recovery_events.csv")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    scn_to_label = dict(zip(events_df["scenario_id"], events_df["event_label"]))
    well_to_reg = dict(zip(wells_df["well_id"], wells_df["region_id"]))

    df = fp_df.copy()
    df["region_id"] = df["well_id"].map(well_to_reg)
    df["day_label"] = df["scenario_id"].map(scn_to_label).fillna("BASELINE_NORMAL")
    # Active pumping days or days containing anomalous scenarios
    active_mask = (df["pumping_sessions_per_day"] > 0) | (df["day_label"].isin(ANOMALY_EVENT_LABELS))
    return df.loc[active_mask].sort_values(["well_id", "observation_date"]).reset_index(drop=True)


def train_anomaly_model(save_artifacts: bool = True) -> Dict[str, object]:
    """Train Model A (Isolation Forest + per-well Median/MAD baselines) without leakage."""
    assert_no_forbidden_features(ANOMALY_FEATURES, task_name="anomaly_model")
    df = prepare_anomaly_dataframe()

    tr_m, va_m, _ = make_chronological_masks(df["observation_date"])
    is_verified_normal = df["day_label"].isin({"BASELINE_NORMAL", "NORMAL_AUTHORIZED"}) & (
        df["feature_quality_flag"] != "SENSOR_DEGRADED"
    )

    train_norm_df = df.loc[tr_m & is_verified_normal.to_numpy()].copy()
    val_norm_df = df.loc[va_m & is_verified_normal.to_numpy()].copy()

    detector = _fit_detector_on_subset(train_norm_df, val_norm_df, alert_quantile=0.95)

    # Also build LWO & LRO detectors inside metadata? Evaluation script computes LWO/LRO cleanly
    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(detector, MODELS_DIR / "anomaly_model.pkl")

        baselines_payload = {
            "version": MODEL_VERSION,
            "data_source": "SYNTHETIC",
            "min_baseline_days": MIN_BASELINE_DAYS,
            "features": ANOMALY_FEATURES,
            "iforest_threshold": detector.iforest_threshold,
            "mad_threshold": detector.mad_threshold,
            "wells": detector.well_baselines,
        }
        (MODELS_DIR / "well_baselines.json").write_text(json.dumps(baselines_payload, indent=2), encoding="utf-8")

    return {
        "model": "Model_A_Well_Anomaly_Detection",
        "version": MODEL_VERSION,
        "train_normal_rows": int(len(train_norm_df)),
        "val_normal_rows": int(len(val_norm_df)),
        "calibrated_wells": int(sum(1 for b in detector.well_baselines.values() if b["sufficient"])),
        "iforest_threshold": round(detector.iforest_threshold, 5),
        "mad_threshold": round(detector.mad_threshold, 5),
    }


if __name__ == "__main__":
    print(json.dumps(train_anomaly_model(save_artifacts=True), indent=2))
