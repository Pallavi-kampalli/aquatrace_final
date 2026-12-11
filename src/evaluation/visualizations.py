"""Generate the 7 AQUATRACE ML evaluation visualizations (synthetic prototype results)."""

from __future__ import annotations

from typing import Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import DEFAULT_SEED, MODELS_DIR, VIZ_DIR
from src.evaluation.leakage_checks import make_chronological_masks
from src.training.train_anomaly import ANOMALY_EVENT_LABELS, prepare_anomaly_dataframe
from src.training.train_event_classifier import EVENT_ALL_FEATURES, build_event_feature_frame
from src.training.train_recovery import RECOVERY_ALL_FEATURES, build_recovery_dataframe
from src.training.train_seasonal import build_seasonal_analysis_frame


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.alpha": 0.45,
            "grid.color": "#CBD5E1",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def generate_ml_visualizations(summary: Dict[str, object]) -> None:
    """Create all 7 requested ML evaluation plots in reports/visualizations/."""
    _apply_style()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 01_anomaly_detection_results.png
    det = joblib.load(MODELS_DIR / "anomaly_model.pkl")
    anom_df = prepare_anomaly_dataframe()
    anom_df["is_anomaly"] = anom_df["day_label"].isin(ANOMALY_EVENT_LABELS).astype(int)
    _, _, te_a = make_chronological_masks(anom_df["observation_date"])
    eval_a = anom_df.loc[te_a & (anom_df["day_label"] != "REGIONAL_SEASONAL_DECLINE")].copy()
    pred_a = det.predict(eval_a)
    suff_a = pred_a["status"] != "INSUFFICIENT_BASELINE"
    scores_norm = pred_a.loc[suff_a & (eval_a["is_anomaly"] == 0), "anomaly_score"].dropna()
    scores_anom = pred_a.loc[suff_a & (eval_a["is_anomaly"] == 1), "anomaly_score"].dropna()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax1.hist(scores_norm, bins=30, density=True, alpha=0.65, color="#0284C7", label="Normal Days (Test)")
    ax1.hist(scores_anom, bins=25, density=True, alpha=0.65, color="#DC2626", label="Anomalous Days (Test)")
    ax1.axvline(det.iforest_threshold, color="#0F172A", ls="--", lw=1.6, label=f"Alert Threshold ({det.iforest_threshold:.3f})")
    ax1.set_xlabel("Isolation Forest Anomaly Score (Higher = More Anomalous)")
    ax1.set_ylabel("Density")
    ax1.set_title("Model A: Anomaly Score Distribution (Chronological Test)")
    ax1.legend(fontsize=8.5)

    res_a = summary["model_A"]["chronological_test"]
    m_names = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]
    iso_vals = [res_a["isolation_forest"]["roc_auc"], res_a["isolation_forest"]["pr_auc"], res_a["isolation_forest"]["precision"], res_a["isolation_forest"]["recall"], res_a["isolation_forest"]["f1"]]
    mad_vals = [res_a["mad_baseline"]["roc_auc"], res_a["mad_baseline"]["pr_auc"], res_a["mad_baseline"]["precision"], res_a["mad_baseline"]["recall"], res_a["mad_baseline"]["f1"]]
    x = np.arange(len(m_names))
    w = 0.35
    ax2.bar(x - w / 2, mad_vals, width=w, color="#94A3B8", label="Median/MAD Baseline")
    ax2.bar(x + w / 2, iso_vals, width=w, color="#0284C7", label="Isolation Forest")
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_names)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Score")
    ax2.set_title("Model A: Isolation Forest vs. MAD Baseline")
    ax2.legend(fontsize=8.5)
    fig.suptitle("AQUATRACE Model A — Per-Well Anomaly Detection (Synthetic Prototype)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "01_anomaly_detection_results.png", dpi=150)
    plt.close(fig)

    # 2. 02_event_classification_confusion_matrix.png
    res_b = summary["model_B"]["chronological_test"]
    hgb_m = res_b["hist_gradient_boosting_primary"]
    cm = np.array(hgb_m["confusion_matrix"])
    labels_b = hgb_m["labels"]
    short_b = [l.replace("_", "\n") for l in labels_b]

    fig, (ax_cm, ax_pc) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks(range(len(labels_b)))
    ax_cm.set_yticks(range(len(labels_b)))
    ax_cm.set_xticklabels(short_b, fontsize=7.5, rotation=35, ha="right")
    ax_cm.set_yticklabels(short_b, fontsize=7.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            ax_cm.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() * 0.55 else "#0F172A", fontsize=8)
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Simulated Label")
    ax_cm.set_title("Calibrated HistGradientBoosting Confusion Matrix (No Auth Status)")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    per_cls = hgb_m["per_class"]
    f1s = [per_cls[l]["f1-score"] for l in labels_b]
    y_pos = np.arange(len(labels_b))
    ax_pc.barh(y_pos, f1s, color="#0284C7")
    ax_pc.set_yticks(y_pos)
    ax_pc.set_yticklabels(labels_b, fontsize=8)
    ax_pc.set_xlim(0, 1.12)
    ax_pc.set_xlabel("Per-Class F1 Score")
    ax_pc.set_title("Per-Class F1 (Chronological Test, Strictly Pre-Recovery)")
    for idx_y, val in enumerate(f1s):
        ax_pc.text(val + 0.02, idx_y, f"{val:.2f}", va="center", fontsize=8.5)
    fig.suptitle("AQUATRACE Model B — Extraction Event Classification (Synthetic Prototype)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "02_event_classification_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. 03_recovery_actual_vs_predicted.png & 4. 04_recovery_prediction_intervals.png
    rec_bundle = joblib.load(MODELS_DIR / "recovery_model.pkl")
    comp_df, _ = build_recovery_dataframe()
    _, _, te_c = make_chronological_masks(comp_df["date"])
    test_c = comp_df.loc[te_c].copy()
    q_pred = rec_bundle.predict(test_c)
    y_true_c = test_c["recovery_time_min"].to_numpy(dtype=float)
    y_med = q_pred["predicted_recovery_time_min"].to_numpy(dtype=float)
    y_low = q_pred["lower_recovery_time_min"].to_numpy(dtype=float)
    y_up = q_pred["upper_recovery_time_min"].to_numpy(dtype=float)

    fig, (ax_sc, ax_res) = plt.subplots(1, 2, figsize=(13, 5.3))
    ax_sc.scatter(y_true_c, y_med, alpha=0.65, color="#0284C7", edgecolor="white", s=45, label="GBR Quantile (q50)")
    lim = max(float(np.max(y_true_c)), float(np.max(y_med))) * 1.05
    ax_sc.plot([0, lim], [0, lim], "k--", lw=1.2, label="1:1 Ideal Line")
    ax_sc.set_xlabel("Actual 90% Recovery Time (min)")
    ax_sc.set_ylabel("Predicted 90% Recovery Time (min)")
    ax_sc.set_title("Actual vs. Predicted Recovery Time (Chronological Test)")
    ax_sc.legend()

    residuals = y_true_c - y_med
    ax_res.hist(residuals, bins=25, color="#0EA5E9", edgecolor="#0369A1", alpha=0.8)
    ax_res.axvline(0.0, color="#0F172A", ls="--", lw=1.2)
    ax_res.set_xlabel("Residual (Actual - Predicted, min)")
    ax_res.set_ylabel("Event Count")
    ax_res.set_title(f"Residual Distribution (MAE={summary['model_C']['chronological_test']['gbr_quantile_median']['mae']:.1f} min)")
    fig.suptitle("AQUATRACE Model C — Post-Pumping Recovery Prediction (Synthetic Prototype)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "03_recovery_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # Plot 4: Prediction Intervals
    order = np.argsort(y_med)
    idx_plot = order[:: max(1, len(order) // 80)]
    x_i = np.arange(len(idx_plot))
    in_band = (y_true_c[idx_plot] >= y_low[idx_plot]) & (y_true_c[idx_plot] <= y_up[idx_plot])

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.fill_between(x_i, y_low[idx_plot], y_up[idx_plot], color="#BAE6FD", alpha=0.65, label="80% Prediction Interval [q10, q90]")
    ax.plot(x_i, y_med[idx_plot], color="#0284C7", lw=1.8, label="Predicted Median (q50)")
    ax.scatter(x_i[in_band], y_true_c[idx_plot][in_band], color="#16A34A", s=28, zorder=5, label="Observed (Inside Interval)")
    ax.scatter(x_i[~in_band], y_true_c[idx_plot][~in_band], color="#DC2626", marker="x", s=36, zorder=6, label="Observed (Outside Interval)")
    cov = summary["model_C"]["chronological_test"]["prediction_interval_80pct"]["empirical_coverage"]
    ax.set_xlabel("Held-Out Test Events (Sorted by Predicted Median)")
    ax.set_ylabel("90% Recovery Time (min)")
    ax.set_title(f"Model C: 80% Quantile Prediction Intervals (Empirical Test Coverage = {cov:.1%})")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "04_recovery_prediction_intervals.png", dpi=150)
    plt.close(fig)

    # 5. 05_seasonal_regional_trends.png
    seas_df, _, _ = build_seasonal_analysis_frame(window_days=21)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    reg_daily = seas_df.groupby(["region_id", "date"], as_index=False)["regional_groundwater_trend_m"].mean()
    reg_daily["dt"] = pd.to_datetime(reg_daily["date"])
    for reg, g in reg_daily.groupby("region_id"):
        g = g.sort_values("dt")
        ax_l.plot(g["dt"], g["regional_groundwater_trend_m"], lw=1.6, label=reg)
    ax_l.axhline(0.0, color="#64748B", ls=":", lw=1.0)
    ax_l.invert_yaxis()
    ax_l.set_title("Regional Peer Trends (Leave-One-Out Anomaly, + = Deeper)")
    ax_l.set_ylabel("Regional Depth Anomaly (m)")
    ax_l.set_xlabel("Date (2025, Synthetic)")
    ax_l.legend(fontsize=7.5, loc="lower left", ncol=2)

    # Show localized anomaly vs peers example
    calm = seas_df[seas_df["regional_decline_indicator"] == "NORMAL"]
    top_row = calm.loc[calm["local_vs_peer_excess_m"].idxmax()]
    loc_wid, loc_reg, loc_dt = top_row["well_id"], top_row["region_id"], pd.Timestamp(top_row["date"])
    win = seas_df[
        (seas_df["region_id"] == loc_reg)
        & (pd.to_datetime(seas_df["date"]) >= loc_dt - pd.Timedelta(days=18))
        & (pd.to_datetime(seas_df["date"]) <= loc_dt + pd.Timedelta(days=18))
    ].copy()
    win["dt"] = pd.to_datetime(win["date"])
    for wid, g in win.groupby("well_id"):
        g = g.sort_values("dt")
        if wid == loc_wid:
            ax_r.plot(g["dt"], g["local_anomaly_m"], color="#DC2626", lw=2.4, label=f"{wid} (Local Anomaly, slope={top_row['well_theil_sen_slope']:.3f} m/d)")
        else:
            ax_r.plot(g["dt"], g["local_anomaly_m"], color="#94A3B8", lw=1.0, alpha=0.7)
    ax_r.invert_yaxis()
    ax_r.set_title(f"Individual vs. Peer Anomalies ({loc_wid} in {loc_reg})")
    ax_r.set_xlabel("Date")
    ax_r.set_ylabel("Well Depth Anomaly vs Own Baseline (m)")
    ax_r.tick_params(axis="x", rotation=25)
    ax_r.legend(fontsize=8)
    fig.suptitle("AQUATRACE Model D — Seasonal & Regional Statistical Analysis (Synthetic Prototype)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "05_seasonal_regional_trends.png", dpi=150)
    plt.close(fig)

    # 6. 06_feature_importance.png (Permutation importance on held-out chronological test for Model B & C)
    ev_bundle = joblib.load(MODELS_DIR / "event_classifier.pkl")
    ev_df = build_event_feature_frame()
    _, _, te_b = make_chronological_masks(ev_df["date"])
    perm_b = permutation_importance(
        ev_bundle.uncalibrated_pipeline,
        ev_df.loc[te_b, EVENT_ALL_FEATURES],
        ev_df.loc[te_b, "event_label"],
        scoring="f1_macro",
        n_repeats=5,
        random_state=DEFAULT_SEED,
        n_jobs=-1,
    )
    top_b_idx = np.argsort(perm_b.importances_mean)[-10:]

    perm_c = permutation_importance(
        rec_bundle.q50_pipeline,
        test_c[RECOVERY_ALL_FEATURES],
        np.log1p(y_true_c) if rec_bundle.use_log1p else y_true_c,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=DEFAULT_SEED,
        n_jobs=-1,
    )
    top_c_idx = np.argsort(perm_c.importances_mean)[-10:]

    fig, (ax_fb, ax_fc) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax_fb.barh(np.array(EVENT_ALL_FEATURES)[top_b_idx], perm_b.importances_mean[top_b_idx], color="#0284C7")
    ax_fb.set_xlabel("Permutation Importance (Macro-F1 Drop)")
    ax_fb.set_title("Model B: Top 10 Prediction-Time Features")

    ax_fc.barh(np.array(RECOVERY_ALL_FEATURES)[top_c_idx], perm_c.importances_mean[top_c_idx], color="#0D9488")
    ax_fc.set_xlabel("Permutation Importance (MAE Increase on log1p scale)")
    ax_fc.set_title("Model C: Top 10 Shutdown-Time Features")
    fig.suptitle("AQUATRACE Permutation Feature Importance (Chronological Held-Out Test)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "06_feature_importance.png", dpi=150)
    plt.close(fig)

    # 7. 07_model_comparison.png
    fig, (ax_m1, ax_m2) = plt.subplots(1, 2, figsize=(14, 5.5))
    # Panel 1: Classification / Anomaly F1 across Chronological, LWO, LRO
    tasks = ["Model A\n(Anomaly F1)", "Model B\n(Event Macro-F1)", "Model D\n(Seasonal Macro-F1)"]
    base_vals = [
        summary["model_A"]["chronological_test"]["mad_baseline"]["f1"],
        summary["model_B"]["chronological_test"]["baseline_logistic_regression"]["macro_f1"],
        summary["model_D"]["chronological_test"]["gb_comparison"]["macro_f1"],
    ]
    chrono_vals = [
        summary["model_A"]["chronological_test"]["isolation_forest"]["f1"],
        summary["model_B"]["chronological_test"]["hist_gradient_boosting_primary"]["macro_f1"],
        summary["model_D"]["chronological_test"]["statistical_theil_mk_loo"]["macro_f1"],
    ]
    lwo_vals = [
        summary["model_A"]["leave_wells_out_test"]["isolation_forest"]["f1"],
        summary["model_B"]["leave_wells_out_test"]["macro_f1"],
        summary["model_D"]["leave_wells_out_test"]["statistical_theil_mk_loo"]["macro_f1"],
    ]
    lro_vals = [
        summary["model_A"]["leave_region_out_test"]["isolation_forest"]["f1"],
        summary["model_B"]["leave_region_out_test"]["macro_f1"],
        summary["model_D"]["leave_region_out_test"]["statistical_theil_mk_loo"]["macro_f1"],
    ]
    xk = np.arange(len(tasks))
    bw = 0.20
    ax_m1.bar(xk - 1.5 * bw, base_vals, width=bw, color="#94A3B8", label="Comparison / Baseline")
    ax_m1.bar(xk - 0.5 * bw, chrono_vals, width=bw, color="#0284C7", label="Primary (Chrono Test)")
    ax_m1.bar(xk + 0.5 * bw, lwo_vals, width=bw, color="#0D9488", label="Primary (Unseen Wells)")
    ax_m1.bar(xk + 1.5 * bw, lro_vals, width=bw, color="#7C3AED", label="Primary (Unseen Region)")
    ax_m1.set_xticks(xk)
    ax_m1.set_xticklabels(tasks)
    ax_m1.set_ylim(0, 1.15)
    ax_m1.set_ylabel("F1 / Macro-F1 Score")
    ax_m1.set_title("Classification & Detection Comparison Across Splits")
    ax_m1.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel 2: Recovery Model C MAE comparison
    rec_models = ["Physics\nBaseline", "Random\nForest", "GBR Quantile\n(q50)"]
    rc = summary["model_C"]["chronological_test"]
    rlw = summary["model_C"]["leave_wells_out_test"]
    rlr = summary["model_C"]["leave_region_out_test"]
    c_maes = [rc["physics_baseline"]["mae"], rc["random_forest"]["mae"], rc["gbr_quantile_median"]["mae"]]
    lw_maes = [rlw["physics_baseline"]["mae"], rlw["random_forest"]["mae"], rlw["gbr_quantile_median"]["mae"]]
    lr_maes = [rlr["physics_baseline"]["mae"], rlr["random_forest"]["mae"], rlr["gbr_quantile_median"]["mae"]]
    xr = np.arange(len(rec_models))
    bw2 = 0.25
    ax_m2.bar(xr - bw2, c_maes, width=bw2, color="#0284C7", label="Chronological Test")
    ax_m2.bar(xr, lw_maes, width=bw2, color="#0D9488", label="Unseen Wells")
    ax_m2.bar(xr + bw2, lr_maes, width=bw2, color="#7C3AED", label="Unseen Region")
    ax_m2.set_xticks(xr)
    ax_m2.set_xticklabels(rec_models)
    ax_m2.set_ylabel("Mean Absolute Error (min, Lower = Better)")
    ax_m2.set_title("Model C: Recovery MAE Across Algorithms & Splits")
    ax_m2.legend(fontsize=8)
    fig.suptitle("AQUATRACE Comprehensive Model & Split Comparison (Synthetic Prototype)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "07_model_comparison.png", dpi=150)
    plt.close(fig)
