"""Evaluation suite for Model D: Seasonal and regional groundwater analysis."""

from __future__ import annotations

import json
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import METADATA_DIR, MODELS_DIR
from src.evaluation.leakage_checks import (
    get_leave_region_out_holdout,
    get_leave_wells_out_holdout,
    make_chronological_masks,
)
from src.training.train_seasonal import (
    GB_COMPARE_CAT_FEATURES,
    GB_COMPARE_NUM_FEATURES,
    SEASONAL_OUTPUT_CLASSES,
    SeasonalRegionalAnalyzer,
    build_seasonal_analysis_frame,
    fit_optional_gb_comparison,
)


def _eval_cls(y_true: pd.Series, y_pred: np.ndarray, labels: List[str]) -> Dict[str, object]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def evaluate_seasonal_model() -> Dict[str, object]:
    """Evaluate statistical analyzer vs GradientBoostingClassifier across splits."""
    bundle = joblib.load(MODELS_DIR / "seasonal_model.pkl")
    analyzer: SeasonalRegionalAnalyzer = bundle["analyzer"]
    gb_pipe = bundle["gb_comparison_pipeline"]

    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    df, _, _ = build_seasonal_analysis_frame(window_days=21)
    tr_m, va_m, te_m = make_chronological_masks(df["date"])

    gb_feats = GB_COMPARE_NUM_FEATURES + GB_COMPARE_CAT_FEATURES
    test_df = df.loc[te_m].copy()
    stat_pred = analyzer.predict(test_df)["status"].to_numpy()
    gb_pred = gb_pipe.predict(test_df[gb_feats])
    y_test = test_df["reference_status"]

    # Check how often REGIONAL_SEASONAL_DECLINE events are misclassified as LOCALIZED_ANOMALY
    reg_ev_mask = test_df["day_event_label"] == "REGIONAL_SEASONAL_DECLINE"
    reg_as_local_stat = (
        round(float(np.mean(stat_pred[reg_ev_mask] == "LOCALIZED_ANOMALY")), 4)
        if reg_ev_mask.any()
        else 0.0
    )
    reg_as_local_gb = (
        round(float(np.mean(gb_pred[reg_ev_mask] == "LOCALIZED_ANOMALY")), 4)
        if reg_ev_mask.any()
        else 0.0
    )

    # Leave-Wells-Out
    tr_wells, ho_wells = get_leave_wells_out_holdout(wells_df)
    lwo_te = df["well_id"].isin(ho_wells)
    lwo_stat = analyzer.predict(df.loc[lwo_te])["status"].to_numpy()
    lwo_gb_pipe = fit_optional_gb_comparison(df.loc[df["well_id"].isin(tr_wells) & tr_m])
    lwo_gb = lwo_gb_pipe.predict(df.loc[lwo_te, gb_feats])

    # Leave-One-Region-Out (TG_REG_WEST)
    tr_reg_w, ho_reg_w = get_leave_region_out_holdout(wells_df, holdout_region="TG_REG_WEST")
    lro_te = df["well_id"].isin(ho_reg_w)
    lro_stat = analyzer.predict(df.loc[lro_te])["status"].to_numpy()

    return {
        "model": "Model_D_Seasonal_Regional_Analysis",
        "labels": SEASONAL_OUTPUT_CLASSES,
        "split_sizes": {"train": int(tr_m.sum()), "val": int(va_m.sum()), "test": int(te_m.sum())},
        "chronological_test": {
            "statistical_theil_mk_loo": _eval_cls(y_test, stat_pred, SEASONAL_OUTPUT_CLASSES),
            "gb_comparison": _eval_cls(y_test, gb_pred, SEASONAL_OUTPUT_CLASSES),
            "regional_decline_misclassified_as_localized_stat": reg_as_local_stat,
            "regional_decline_misclassified_as_localized_gb": reg_as_local_gb,
        },
        "leave_wells_out_test": {
            "statistical_theil_mk_loo": _eval_cls(df.loc[lwo_te, "reference_status"], lwo_stat, SEASONAL_OUTPUT_CLASSES),
            "gb_comparison": _eval_cls(df.loc[lwo_te, "reference_status"], lwo_gb, SEASONAL_OUTPUT_CLASSES),
        },
        "leave_region_out_test": {
            "holdout_region": "TG_REG_WEST",
            "statistical_theil_mk_loo": _eval_cls(df.loc[lro_te, "reference_status"], lro_stat, SEASONAL_OUTPUT_CLASSES),
        },
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_seasonal_model(), indent=2))
