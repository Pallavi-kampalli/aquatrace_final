"""Evaluation suite for Model B: Extraction event classification."""

from __future__ import annotations

import json
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_SEED, METADATA_DIR, MODELS_DIR
from src.evaluation.leakage_checks import (
    get_leave_region_out_holdout,
    get_leave_wells_out_holdout,
    make_chronological_masks,
)
from src.training.train_event_classifier import (
    EVENT_ALL_FEATURES,
    EVENT_CAT_FEATURES,
    EVENT_NUM_FEATURES,
    EventClassifierBundle,
    build_event_feature_frame,
    fit_tuned_calibrated_classifiers,
    make_event_preprocessor,
)


def _multiclass_brier_and_ece(y_true: pd.Series, probs: np.ndarray, classes: List[str], n_bins: int = 10) -> Dict[str, float]:
    """Compute multiclass Brier score and top-label Expected Calibration Error (ECE)."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[str(v)] for v in y_true])
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return {"multiclass_brier": round(brier, 4), "ece": round(ece, 4)}


def _eval_predictions(y_true: pd.Series, y_pred: np.ndarray, labels: List[str]) -> Dict[str, object]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def evaluate_event_classifier_model() -> Dict[str, object]:
    """Evaluate Model B across baselines, RF vs HGB, calibration, abstention, and holdout splits."""
    bundle: EventClassifierBundle = joblib.load(MODELS_DIR / "event_classifier.pkl")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    df = build_event_feature_frame()
    labels = sorted(df["event_label"].unique().tolist())

    tr_m, va_m, te_m = make_chronological_masks(df["date"])
    X_train = df.loc[tr_m, EVENT_ALL_FEATURES]
    y_train = df.loc[tr_m, "event_label"]
    X_test = df.loc[te_m, EVENT_ALL_FEATURES]
    y_test = df.loc[te_m, "event_label"]

    # Baselines fit on X_train only
    dummy = Pipeline([("prep", make_event_preprocessor(EVENT_NUM_FEATURES, EVENT_CAT_FEATURES, False)), ("clf", DummyClassifier(strategy="most_frequent"))])
    dummy.fit(X_train, y_train)
    logreg = Pipeline([("prep", make_event_preprocessor(EVENT_NUM_FEATURES, EVENT_CAT_FEATURES, True)), ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=DEFAULT_SEED))])
    logreg.fit(X_train, y_train)

    # Primary calibrated HGB predictions + abstention analysis
    pred_out = bundle.predict(df.loc[te_m])
    hgb_raw_pred = pred_out["raw_predicted_label"].to_numpy()
    hgb_probs = bundle.predict_proba(df.loc[te_m])
    uncal_probs = bundle.uncalibrated_pipeline.predict_proba(X_test)
    rf_pred = bundle.rf_pipeline.predict(X_test)
    rf_probs = bundle.rf_pipeline.predict_proba(X_test)

    abstained = pred_out["abstained"].to_numpy()
    accepted_acc = (
        round(float(accuracy_score(y_test.loc[~abstained], pred_out.loc[~abstained, "predicted_label"])), 4)
        if (~abstained).any()
        else float("nan")
    )

    # Calibration metrics
    cal_metrics = {
        "hgb_uncalibrated": _multiclass_brier_and_ece(y_test, uncal_probs, list(bundle.uncalibrated_pipeline.classes_)),
        "hgb_calibrated": _multiclass_brier_and_ece(y_test, hgb_probs, list(bundle.calibrated_model.classes_)),
        "random_forest": _multiclass_brier_and_ece(y_test, rf_probs, list(bundle.rf_pipeline.classes_)),
    }

    # Ablation WITH extraction_authorization_status
    cat_with_auth = EVENT_CAT_FEATURES + ["extraction_authorization_status"]
    auth_fit = fit_tuned_calibrated_classifiers(
        df=df,
        tr_mask=tr_m,
        va_mask=va_m,
        num_cols=EVENT_NUM_FEATURES,
        cat_cols=cat_with_auth,
        allow_auth_status=True,
    )
    auth_pred = auth_fit["bundle"].predict(df.loc[te_m])["raw_predicted_label"].to_numpy()

    # Leave-Wells-Out evaluation (train+val on train_wells, test on holdout_wells)
    tr_wells, ho_wells = get_leave_wells_out_holdout(wells_df)
    lwo_tr = df["well_id"].isin(tr_wells) & tr_m
    lwo_va = df["well_id"].isin(tr_wells) & va_m
    lwo_te = df["well_id"].isin(ho_wells)
    lwo_fit = fit_tuned_calibrated_classifiers(
        df=df,
        tr_mask=lwo_tr,
        va_mask=lwo_va,
        num_cols=EVENT_NUM_FEATURES,
        cat_cols=EVENT_CAT_FEATURES,
        allow_auth_status=False,
    )
    lwo_pred = lwo_fit["bundle"].predict(df.loc[lwo_te])["raw_predicted_label"].to_numpy()

    # Leave-One-Region-Out evaluation (TG_REG_WEST held out)
    tr_reg_w, ho_reg_w = get_leave_region_out_holdout(wells_df, holdout_region="TG_REG_WEST")
    lro_tr = df["well_id"].isin(tr_reg_w) & tr_m
    lro_va = df["well_id"].isin(tr_reg_w) & va_m
    lro_te = df["well_id"].isin(ho_reg_w)
    lro_fit = fit_tuned_calibrated_classifiers(
        df=df,
        tr_mask=lro_tr,
        va_mask=lro_va,
        num_cols=EVENT_NUM_FEATURES,
        cat_cols=EVENT_CAT_FEATURES,
        allow_auth_status=False,
    )
    lro_pred = lro_fit["bundle"].predict(df.loc[lro_te])["raw_predicted_label"].to_numpy()

    return {
        "model": "Model_B_Extraction_Event_Classification",
        "class_distribution": df["event_label"].value_counts().to_dict(),
        "split_sizes": {"train": int(tr_m.sum()), "val_calibration": int(va_m.sum()), "test": int(te_m.sum())},
        "chronological_test": {
            "baseline_dummy": _eval_predictions(y_test, dummy.predict(X_test), labels),
            "baseline_logistic_regression": _eval_predictions(y_test, logreg.predict(X_test), labels),
            "random_forest": _eval_predictions(y_test, rf_pred, labels),
            "hist_gradient_boosting_primary": _eval_predictions(y_test, hgb_raw_pred, labels),
            "abstention_summary": {
                "confidence_threshold": bundle.confidence_threshold,
                "insufficient_evidence_count": int(abstained.sum()),
                "abstention_rate": round(float(abstained.mean()), 4),
                "selective_accuracy_accepted": accepted_acc,
            },
            "calibration": cal_metrics,
        },
        "authorization_status_ablation": {
            "without_auth_status_macro_f1": _eval_predictions(y_test, hgb_raw_pred, labels)["macro_f1"],
            "with_auth_status_macro_f1": _eval_predictions(y_test, auth_pred, labels)["macro_f1"],
            "with_auth_status_detail": _eval_predictions(y_test, auth_pred, labels),
        },
        "leave_wells_out_test": _eval_predictions(df.loc[lwo_te, "event_label"], lwo_pred, labels),
        "leave_region_out_test": _eval_predictions(df.loc[lro_te, "event_label"], lro_pred, labels),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_event_classifier_model(), indent=2))
