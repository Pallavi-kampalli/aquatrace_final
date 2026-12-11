"""Evaluation suite for Model A: Per-well behavioral anomaly detection."""

from __future__ import annotations

import json
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.config import METADATA_DIR, MODELS_DIR
from src.evaluation.leakage_checks import (
    get_leave_region_out_holdout,
    get_leave_wells_out_holdout,
    make_chronological_masks,
)
from src.training.train_anomaly import (
    ANOMALY_EVENT_LABELS,
    WellAnomalyDetector,
    _fit_detector_on_subset,
    prepare_anomaly_dataframe,
)


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    pos_rate = float(np.mean(y_true))
    roc = float(roc_auc_score(y_true, scores)) if 0.0 < pos_rate < 1.0 else float("nan")
    ap = float(average_precision_score(y_true, scores)) if pos_rate > 0.0 else float("nan")
    neg_mask = y_true == 0
    fpr = float(np.mean(y_pred[neg_mask] == 1)) if neg_mask.any() else float("nan")
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(ap, 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
        "support_pos": int(np.sum(y_true == 1)),
        "support_neg": int(np.sum(y_true == 0)),
    }


def _evaluate_detector(detector: WellAnomalyDetector, eval_df: pd.DataFrame) -> Dict[str, object]:
    """Evaluate IsolationForest and MAD baseline on sufficient-baseline rows."""
    pred_df = detector.predict(eval_df)
    suff = pred_df["status"] != "INSUFFICIENT_BASELINE"
    sub_true = eval_df.loc[suff, "is_anomaly"].to_numpy()
    sub_pred = pred_df.loc[suff]

    iso_pred = (sub_pred["status"] == "ANOMALOUS").astype(int).to_numpy()
    mad_pred = (sub_pred["mad_status"] == "ANOMALOUS").astype(int).to_numpy()
    return {
        "evaluated_rows": int(suff.sum()),
        "insufficient_baseline_rows": int((~suff).sum()),
        "isolation_forest": _binary_metrics(sub_true, iso_pred, sub_pred["anomaly_score"].to_numpy()),
        "mad_baseline": _binary_metrics(sub_true, mad_pred, sub_pred["mad_score"].to_numpy()),
    }


def evaluate_anomaly_model() -> Dict[str, object]:
    """Run chronological, Leave-Wells-Out, and Leave-Region-Out evaluation for Model A."""
    detector: WellAnomalyDetector = joblib.load(MODELS_DIR / "anomaly_model.pkl")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    df = prepare_anomaly_dataframe()
    df["is_anomaly"] = df["day_label"].isin(ANOMALY_EVENT_LABELS).astype(int)

    tr_m, va_m, te_m = make_chronological_masks(df["observation_date"])
    is_normal = df["day_label"].isin({"BASELINE_NORMAL", "NORMAL_AUTHORIZED"}) & (
        df["feature_quality_flag"] != "SENSOR_DEGRADED"
    )

    # 1. Chronological held-out test (Nov-Dec), excluding REGIONAL_SEASONAL_DECLINE from binary local anomaly
    chrono_eval_df = df.loc[te_m & (df["day_label"] != "REGIONAL_SEASONAL_DECLINE")].copy()
    chrono_res = _evaluate_detector(detector, chrono_eval_df)

    # Measure false-alarm rate on REGIONAL_SEASONAL_DECLINE days specifically
    reg_dec_df = df.loc[te_m & (df["day_label"] == "REGIONAL_SEASONAL_DECLINE")].copy()
    if len(reg_dec_df) > 0:
        reg_pred = detector.predict(reg_dec_df)
        suff_r = reg_pred["status"] != "INSUFFICIENT_BASELINE"
        chrono_res["regional_decline_false_alarm_rate_iforest"] = round(
            float(np.mean(reg_pred.loc[suff_r, "status"] == "ANOMALOUS")), 4
        )
        chrono_res["regional_decline_false_alarm_rate_mad"] = round(
            float(np.mean(reg_pred.loc[suff_r, "mad_status"] == "ANOMALOUS")), 4
        )

    # 2. Leave-Wells-Out evaluation with explicit unseen-well calibration
    tr_wells, ho_wells = get_leave_wells_out_holdout(wells_df)
    lwo_train_norm = df.loc[df["well_id"].isin(tr_wells) & tr_m & is_normal.to_numpy()].copy()
    lwo_val_norm = df.loc[df["well_id"].isin(tr_wells) & va_m & is_normal.to_numpy()].copy()
    lwo_det = _fit_detector_on_subset(lwo_train_norm, lwo_val_norm, alert_quantile=0.95)

    # Uncalibrated unseen wells must return INSUFFICIENT_BASELINE
    uncal_pred = lwo_det.predict(df.loc[df["well_id"].isin(ho_wells)].head(10))
    uncalibrated_all_insufficient = bool((uncal_pred["status"] == "INSUFFICIENT_BASELINE").all())

    # Calibrate unseen wells on first-quarter normal days (<= 2025-03-31) and evaluate on >= 2025-04-01
    calib_mask = df["well_id"].isin(ho_wells) & (df["observation_date"] <= "2025-03-31") & is_normal.to_numpy()
    for wid, g in df.loc[calib_mask].groupby("well_id"):
        lwo_det.calibrate_well(str(wid), g)

    lwo_eval_df = df.loc[
        df["well_id"].isin(ho_wells)
        & (df["observation_date"] >= "2025-04-01")
        & (df["day_label"] != "REGIONAL_SEASONAL_DECLINE")
    ].copy()
    lwo_res = _evaluate_detector(lwo_det, lwo_eval_df)
    lwo_res["holdout_wells"] = ho_wells
    lwo_res["uncalibrated_returned_insufficient"] = uncalibrated_all_insufficient

    # 3. Leave-One-Region-Out evaluation (TG_REG_WEST held out)
    tr_reg_wells, ho_reg_wells = get_leave_region_out_holdout(wells_df, holdout_region="TG_REG_WEST")
    lro_train_norm = df.loc[df["well_id"].isin(tr_reg_wells) & tr_m & is_normal.to_numpy()].copy()
    lro_val_norm = df.loc[df["well_id"].isin(tr_reg_wells) & va_m & is_normal.to_numpy()].copy()
    lro_det = _fit_detector_on_subset(lro_train_norm, lro_val_norm, alert_quantile=0.95)
    for wid, g in df.loc[df["well_id"].isin(ho_reg_wells) & (df["observation_date"] <= "2025-03-31") & is_normal.to_numpy()].groupby("well_id"):
        lro_det.calibrate_well(str(wid), g)
    lro_eval_df = df.loc[
        df["well_id"].isin(ho_reg_wells)
        & (df["observation_date"] >= "2025-04-01")
        & (df["day_label"] != "REGIONAL_SEASONAL_DECLINE")
    ].copy()
    lro_res = _evaluate_detector(lro_det, lro_eval_df)
    lro_res["holdout_region"] = "TG_REG_WEST"

    return {
        "model": "Model_A_Well_Anomaly_Detection",
        "train_normal_rows": int((tr_m & is_normal.to_numpy()).sum()),
        "val_normal_rows": int((va_m & is_normal.to_numpy()).sum()),
        "chronological_test": chrono_res,
        "leave_wells_out_test": lwo_res,
        "leave_region_out_test": lro_res,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_anomaly_model(), indent=2))
