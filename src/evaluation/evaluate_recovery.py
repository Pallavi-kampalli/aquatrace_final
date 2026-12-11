"""Evaluation suite for Model C: Post-pumping groundwater recovery prediction."""

from __future__ import annotations

import json
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    r2_score,
    root_mean_squared_error,
)

from src.config import METADATA_DIR, MODELS_DIR
from src.evaluation.leakage_checks import (
    get_leave_region_out_holdout,
    get_leave_wells_out_holdout,
    make_chronological_masks,
)
from src.training.train_recovery import (
    RECOVERY_ALL_FEATURES,
    RecoveryQuantileBundle,
    build_recovery_dataframe,
    fit_recovery_bundle,
)


def _point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "n": int(len(y_true)),
    }


def _evaluate_bundle(bundle: RecoveryQuantileBundle, eval_df: pd.DataFrame) -> Dict[str, object]:
    y_true = eval_df["recovery_time_min"].to_numpy(dtype=float)
    q_preds = bundle.predict(eval_df)
    y_q10 = q_preds["lower_recovery_time_min"].to_numpy(dtype=float)
    y_q50 = q_preds["predicted_recovery_time_min"].to_numpy(dtype=float)
    y_q90 = q_preds["upper_recovery_time_min"].to_numpy(dtype=float)

    rf_pred = np.maximum(0.0, bundle.rf_pipeline.predict(eval_df[RECOVERY_ALL_FEATURES]))
    phys_pred = bundle.physics_baseline.predict(eval_df)

    coverage = float(np.mean((y_true >= y_q10) & (y_true <= y_q90)))
    avg_width = float(np.mean(y_q90 - y_q10))

    return {
        "physics_baseline": _point_metrics(y_true, phys_pred),
        "random_forest": _point_metrics(y_true, rf_pred),
        "gbr_quantile_median": _point_metrics(y_true, y_q50),
        "quantile_losses": {
            "pinball_q10": round(float(mean_pinball_loss(y_true, y_q10, alpha=0.10)), 3),
            "pinball_q50": round(float(mean_pinball_loss(y_true, y_q50, alpha=0.50)), 3),
            "pinball_q90": round(float(mean_pinball_loss(y_true, y_q90, alpha=0.90)), 3),
        },
        "prediction_interval_80pct": {
            "empirical_coverage": round(coverage, 4),
            "target_coverage": 0.80,
            "mean_interval_width_min": round(avg_width, 2),
            "nonnegative_and_ordered": bool(
                (y_q10 >= 0.0).all() and (y_q10 <= y_q50).all() and (y_q50 <= y_q90).all()
            ),
        },
    }


def evaluate_recovery_model() -> Dict[str, object]:
    """Evaluate Model C across chronological, unseen-well, unseen-region, and censored subsets."""
    bundle: RecoveryQuantileBundle = joblib.load(MODELS_DIR / "recovery_model.pkl")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    complete_df, censored_df = build_recovery_dataframe()

    tr_m, va_m, te_m = make_chronological_masks(complete_df["date"])
    chrono_res = _evaluate_bundle(bundle, complete_df.loc[te_m])

    # Leave-Wells-Out
    tr_wells, ho_wells = get_leave_wells_out_holdout(wells_df)
    lwo_train = complete_df.loc[complete_df["well_id"].isin(tr_wells) & (tr_m | va_m)].copy()
    lwo_test = complete_df.loc[complete_df["well_id"].isin(ho_wells)].copy()
    lwo_bundle = fit_recovery_bundle(lwo_train, use_log1p=bundle.use_log1p)
    lwo_res = _evaluate_bundle(lwo_bundle, lwo_test)

    # Leave-One-Region-Out (TG_REG_WEST)
    tr_reg_w, ho_reg_w = get_leave_region_out_holdout(wells_df, holdout_region="TG_REG_WEST")
    lro_train = complete_df.loc[complete_df["well_id"].isin(tr_reg_w) & (tr_m | va_m)].copy()
    lro_test = complete_df.loc[complete_df["well_id"].isin(ho_reg_w)].copy()
    lro_bundle = fit_recovery_bundle(lro_train, use_log1p=bundle.use_log1p)
    lro_res = _evaluate_bundle(lro_bundle, lro_test)

    # Separate handling of censored / non-complete recovery events
    censored_summary: Dict[str, object] = {
        "total_excluded_from_supervised_training": int(len(censored_df)),
        "by_event_quality": censored_df["event_quality"].value_counts().to_dict(),
    }
    partial_cens = censored_df[
        (censored_df["event_quality"] == "PARTIAL_RECOVERY_CENSORED")
        & censored_df["maximum_drawdown_m"].notna()
    ].copy()
    if len(partial_cens) > 0:
        cens_preds = bundle.predict(partial_cens)
        censored_summary["partial_recovery_censored_predictions"] = {
            "count": int(len(partial_cens)),
            "median_predicted_recovery_min": round(float(cens_preds["predicted_recovery_time_min"].median()), 2),
            "median_upper_90_min": round(float(cens_preds["upper_recovery_time_min"].median()), 2),
            "note": "Right-censored events where 90% recovery was not reached before horizon or next pumping session.",
        }

    return {
        "model": "Model_C_Groundwater_Recovery_Prediction",
        "split_sizes": {"train_val_complete": int((tr_m | va_m).sum()), "test_complete": int(te_m.sum())},
        "chronological_test": chrono_res,
        "leave_wells_out_test": lwo_res,
        "leave_region_out_test": lro_res,
        "censored_events_analysis": censored_summary,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_recovery_model(), indent=2))
