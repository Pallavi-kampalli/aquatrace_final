"""Master training, evaluation, comparison, limitation reporting, and visualization runner.

Usage:
    python -m src.evaluation.evaluate_models
"""

from __future__ import annotations

import json
import time
from typing import Dict

from src.config import REPORTS_DIR
from src.evaluation.evaluate_anomaly import evaluate_anomaly_model
from src.evaluation.evaluate_event_classifier import evaluate_event_classifier_model
from src.evaluation.evaluate_recovery import evaluate_recovery_model
from src.evaluation.evaluate_seasonal import evaluate_seasonal_model
from src.evaluation.visualizations import generate_ml_visualizations
from src.training.train_anomaly import train_anomaly_model
from src.training.train_event_classifier import train_event_classifier_model
from src.training.train_recovery import train_recovery_model
from src.training.train_seasonal import train_seasonal_model


def _write_model_evaluation_md(summary: Dict[str, object]) -> None:
    a = summary["model_A"]
    b = summary["model_B"]
    c = summary["model_C"]
    d = summary["model_D"]

    lines = [
        "# AQUATRACE Model Evaluation Report (Synthetic Prototype)",
        "",
        "> **PROVENANCE DISCLAIMER:** All models and metrics below were computed on **100% SYNTHETIC** prototype datasets (`data_source = SYNTHETIC`). These results do **not** establish real-world illegal groundwater extraction detection capability.",
        "",
        "## Validation & Anti-Leakage Protocol",
        "- **Chronological Split:** Train = `2025-01-01` to `2025-08-31` | Validation/Calibration = `2025-09-01` to `2025-10-31` | Untouched Test = `2025-11-01` to `2025-12-31`.",
        "- **Grouped Event Validation:** Events never span train/test splits; hyperparameter tuning uses `StratifiedGroupKFold`/`GroupKFold` grouped by `well_id` on training data only.",
        "- **Held-Out Well Validation:** 10 unseen borewells (2 per region) held out completely during training.",
        "- **Held-Out Region Validation:** `TG_REG_WEST` (10 borewells) held out completely during training.",
        "",
        "---",
        "",
        "## Model A: Per-Well Behavioral Anomaly Detection",
        f"- **Primary Algorithm:** Isolation Forest (`models/anomaly_model.pkl`) + per-well Median/MAD baselines (`models/well_baselines.json`).",
        f"- **Training / Calibration Normal Observations:** `{a['train_normal_rows']:,}` train normal rows, `{a['val_normal_rows']:,}` held-out normal calibration rows.",
        "",
        "| Split | Algorithm | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_key, split_name in [
        ("chronological_test", "Chronological Test"),
        ("leave_wells_out_test", "Leave-Wells-Out (Calibrated)"),
        ("leave_region_out_test", "Leave-Region-Out (Calibrated)"),
    ]:
        for algo_key, algo_name in [("mad_baseline", "Median/MAD Baseline"), ("isolation_forest", "Isolation Forest")]:
            m = a[split_key][algo_key]
            lines.append(
                f"| {split_name} | {algo_name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['false_positive_rate']:.4f} |"
            )

    lines.extend(
        [
            f"- **Uncalibrated unseen wells:** Returned `INSUFFICIENT_BASELINE` on 100% of test rows (`{a['leave_wells_out_test']['uncalibrated_returned_insufficient']}`).",
            f"- **Regional decline false-alarm rate (single-well detector on `REGIONAL_SEASONAL_DECLINE`):** Isolation Forest = `{a['chronological_test'].get('regional_decline_false_alarm_rate_iforest', 'n/a')}`, MAD = `{a['chronological_test'].get('regional_decline_false_alarm_rate_mad', 'n/a')}`.",
            "",
            "---",
            "",
            "## Model B: Extraction Event Classification",
            f"- **Primary Algorithm:** Calibrated `HistGradientBoostingClassifier` (`models/event_classifier.pkl`).",
            "- **Strict Prediction-Time Exclusions:** `event_id`, `scenario_id`, `event_label`, `extraction_authorization_status`, `recovery_rate_m_per_hour`, `recovery_time_min`, `event_quality`, and all post-shutdown/future fields.",
            f"- **Split Sizes:** Train = `{b['split_sizes']['train']}`, Val/Calib = `{b['split_sizes']['val_calibration']}`, Untouched Test = `{b['split_sizes']['test']}`.",
            "",
            "| Split | Algorithm | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m_key, m_name in [
        ("baseline_dummy", "Dummy (Most Frequent)"),
        ("baseline_logistic_regression", "Logistic Regression"),
        ("random_forest", "RandomForestClassifier"),
        ("hist_gradient_boosting_primary", "HistGradientBoosting (Calibrated)"),
    ]:
        m = b["chronological_test"][m_key]
        lines.append(
            f"| Chronological Test | {m_name} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |"
        )
    for split_k, split_lbl in [("leave_wells_out_test", "Leave-Wells-Out"), ("leave_region_out_test", "Leave-Region-Out")]:
        m = b[split_k]
        lines.append(
            f"| {split_lbl} | HistGradientBoosting (Calibrated) | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |"
        )

    ab = b["chronological_test"]["abstention_summary"]
    cal = b["chronological_test"]["calibration"]
    lines.extend(
        [
            "",
            f"- **Confidence Abstention (`INSUFFICIENT_EVIDENCE` when max prob < {ab['confidence_threshold']}):** Abstained on `{ab['insufficient_evidence_count']}` test events (`{ab['abstention_rate']:.2%}`); accuracy on accepted predictions = `{ab['selective_accuracy_accepted']:.4f}`.",
            f"- **Probability Calibration (Chronological Test):** Uncalibrated HGB (Brier=`{cal['hgb_uncalibrated']['multiclass_brier']:.4f}`, ECE=`{cal['hgb_uncalibrated']['ece']:.4f}`) vs. Calibrated HGB (Brier=`{cal['hgb_calibrated']['multiclass_brier']:.4f}`, ECE=`{cal['hgb_calibrated']['ece']:.4f}`).",
            f"- **Authorization Status Ablation:** Without `extraction_authorization_status` Macro-F1 = `{b['authorization_status_ablation']['without_auth_status_macro_f1']:.4f}` vs. With field = `{b['authorization_status_ablation']['with_auth_status_macro_f1']:.4f}`.",
            "",
            "### Per-Class Performance (Calibrated HistGradientBoosting, Chronological Test)",
            "",
            "| Event Label | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    hgb_pc = b["chronological_test"]["hist_gradient_boosting_primary"]["per_class"]
    for lbl in b["chronological_test"]["hist_gradient_boosting_primary"]["labels"]:
        r = hgb_pc[lbl]
        lines.append(f"| `{lbl}` | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1-score']:.4f} | {int(r['support'])} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Model C: Groundwater Recovery Prediction",
            "- **Primary Algorithm:** Three quantile `GradientBoostingRegressor` models (`alpha = 0.10, 0.50, 0.90`) with `log1p` target transformation (`models/recovery_model.pkl`).",
            "- **90% Recovery Definition:** Minutes after pump shutdown to recover 90% of `maximum_drawdown_m` (`RECOVERY_THRESHOLD_FRACTION = 0.90`). Predicts short-term post-pumping equilibration, **not** long-term aquifer recharge.",
            f"- **Supervised Split Sizes (`COMPLETE` events only):** Train+Val = `{c['split_sizes']['train_val_complete']}`, Untouched Test = `{c['split_sizes']['test_complete']}`; Excluded censored/fault/no-drawdown events = `{c['censored_events_analysis']['total_excluded_from_supervised_training']}`.",
            "",
            "| Split | Algorithm | MAE (min) | RMSE (min) | R2 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for s_key, s_lbl in [
        ("chronological_test", "Chronological Test"),
        ("leave_wells_out_test", "Leave-Wells-Out"),
        ("leave_region_out_test", "Leave-Region-Out"),
    ]:
        for a_key, a_lbl in [
            ("physics_baseline", "Physics Exponential Baseline"),
            ("random_forest", "RandomForestRegressor"),
            ("gbr_quantile_median", "GBR Quantile (q50)"),
        ]:
            m = c[s_key][a_key]
            lines.append(f"| {s_lbl} | {a_lbl} | {m['mae']:.3f} | {m['rmse']:.3f} | {m['r2']:.4f} |")

    ql = c["chronological_test"]["quantile_losses"]
    pi = c["chronological_test"]["prediction_interval_80pct"]
    lines.extend(
        [
            "",
            f"- **Quantile Pinball Losses (Chronological Test):** q10=`{ql['pinball_q10']:.3f}`, q50=`{ql['pinball_q50']:.3f}`, q90=`{ql['pinball_q90']:.3f}`.",
            f"- **80% Prediction Interval Coverage:** Empirical coverage = `{pi['empirical_coverage']:.2%}` (target `80%`), mean interval width = `{pi['mean_interval_width_min']:.2f} min`, nonnegative & ordered = `{pi['nonnegative_and_ordered']}`.",
            f"- **Censored Events Analysis:** `{c['censored_events_analysis']['by_event_quality']}`.",
            "",
            "---",
            "",
            "## Model D: Seasonal & Regional Analysis",
            "- **Primary Methods:** Theil-Sen slope estimator, Mann-Kendall trend test, leave-one-out regional peer comparison, rolling rainfall analysis, and minimum data sufficiency rules (`models/seasonal_model.pkl`, `models/seasonal_config.json`).",
            "",
            "| Split | Method | Accuracy | Macro-F1 | Weighted-F1 |",
            "|---|---|---:|---:|---:|",
            f"| Chronological Test | Statistical (Theil-Sen + MK + LOO Peers) | {d['chronological_test']['statistical_theil_mk_loo']['accuracy']:.4f} | {d['chronological_test']['statistical_theil_mk_loo']['macro_f1']:.4f} | {d['chronological_test']['statistical_theil_mk_loo']['weighted_f1']:.4f} |",
            f"| Chronological Test | Optional GradientBoostingClassifier | {d['chronological_test']['gb_comparison']['accuracy']:.4f} | {d['chronological_test']['gb_comparison']['macro_f1']:.4f} | {d['chronological_test']['gb_comparison']['weighted_f1']:.4f} |",
            f"| Leave-Wells-Out | Statistical (Theil-Sen + MK + LOO Peers) | {d['leave_wells_out_test']['statistical_theil_mk_loo']['accuracy']:.4f} | {d['leave_wells_out_test']['statistical_theil_mk_loo']['macro_f1']:.4f} | {d['leave_wells_out_test']['statistical_theil_mk_loo']['weighted_f1']:.4f} |",
            f"| Leave-Region-Out | Statistical (Theil-Sen + MK + LOO Peers) | {d['leave_region_out_test']['statistical_theil_mk_loo']['accuracy']:.4f} | {d['leave_region_out_test']['statistical_theil_mk_loo']['macro_f1']:.4f} | {d['leave_region_out_test']['statistical_theil_mk_loo']['weighted_f1']:.4f} |",
            "",
            f"- **Regional Decline Misclassification as `LOCALIZED_ANOMALY`:** Statistical = `{d['chronological_test']['regional_decline_misclassified_as_localized_stat']:.2%}`, GBDT comparison = `{d['chronological_test']['regional_decline_misclassified_as_localized_gb']:.2%}`.",
        ]
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "model_evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def _write_model_comparison_md(summary: Dict[str, object]) -> None:
    a = summary["model_A"]["chronological_test"]
    b = summary["model_B"]["chronological_test"]
    ab_b = summary["model_B"]["authorization_status_ablation"]
    c = summary["model_C"]["chronological_test"]
    d = summary["model_D"]["chronological_test"]

    lines = [
        "# AQUATRACE Model & Baseline Comparison (Synthetic Prototype)",
        "",
        "> All comparisons below reflect **100% SYNTHETIC** benchmark evaluations on the untouched chronological test window (`2025-11-01` to `2025-12-31`).",
        "",
        "## 1. Model A — Isolation Forest vs. Median/MAD Baseline",
        f"- **Isolation Forest:** ROC-AUC=`{a['isolation_forest']['roc_auc']:.4f}`, PR-AUC=`{a['isolation_forest']['pr_auc']:.4f}`, F1=`{a['isolation_forest']['f1']:.4f}`, FPR=`{a['isolation_forest']['false_positive_rate']:.4f}`.",
        f"- **Median/MAD Baseline:** ROC-AUC=`{a['mad_baseline']['roc_auc']:.4f}`, PR-AUC=`{a['mad_baseline']['pr_auc']:.4f}`, F1=`{a['mad_baseline']['f1']:.4f}`, FPR=`{a['mad_baseline']['false_positive_rate']:.4f}`.",
        "- **Takeaway:** Per-well Median/MAD normalization removes static inter-well scale differences; Isolation Forest captures multi-feature joint deviations (e.g., rapid drawdown coupled with duration/current) better than an isotropic L2 MAD score.",
        "",
        "## 2. Model B — HistGradientBoosting vs. RandomForest vs. Baselines & Auth-Status Ablation",
        f"- **Dummy Majority:** Accuracy=`{b['baseline_dummy']['accuracy']:.4f}`, Macro-F1=`{b['baseline_dummy']['macro_f1']:.4f}`.",
        f"- **Logistic Regression:** Accuracy=`{b['baseline_logistic_regression']['accuracy']:.4f}`, Macro-F1=`{b['baseline_logistic_regression']['macro_f1']:.4f}`.",
        f"- **RandomForestClassifier:** Accuracy=`{b['random_forest']['accuracy']:.4f}`, Macro-F1=`{b['random_forest']['macro_f1']:.4f}`.",
        f"- **Calibrated HistGradientBoosting (Primary, No Auth Status):** Accuracy=`{b['hist_gradient_boosting_primary']['accuracy']:.4f}`, Macro-F1=`{b['hist_gradient_boosting_primary']['macro_f1']:.4f}`.",
        f"- **Authorization Status Ablation:** Adding `extraction_authorization_status` shifts Macro-F1 from `{ab_b['without_auth_status_macro_f1']:.4f}` to `{ab_b['with_auth_status_macro_f1']:.4f}`. Because unverified/unauthorized extraction does not declare itself in real telemetry, the primary saved model excludes `extraction_authorization_status`.",
        "",
        "## 3. Model C — Quantile GBR vs. RandomForest vs. Physics Exponential Baseline",
        f"- **Physics Exponential Baseline:** MAE=`{c['physics_baseline']['mae']:.3f} min`, RMSE=`{c['physics_baseline']['rmse']:.3f} min`, R2=`{c['physics_baseline']['r2']:.4f}`.",
        f"- **RandomForestRegressor:** MAE=`{c['random_forest']['mae']:.3f} min`, RMSE=`{c['random_forest']['rmse']:.3f} min`, R2=`{c['random_forest']['r2']:.4f}`.",
        f"- **GBR Quantile Median (q50):** MAE=`{c['gbr_quantile_median']['mae']:.3f} min`, RMSE=`{c['gbr_quantile_median']['rmse']:.3f} min`, R2=`{c['gbr_quantile_median']['r2']:.4f}`.",
        "- **Takeaway:** GBR Quantile regression additionally supplies calibrated `[q10, q90]` uncertainty intervals alongside competitive median point accuracy.",
        "",
        "## 4. Model D — Statistical Trend/Peer Analyzer vs. GradientBoostingClassifier",
        f"- **Statistical Analyzer (Theil-Sen + Mann-Kendall + LOO Peers + Rainfall):** Accuracy=`{d['statistical_theil_mk_loo']['accuracy']:.4f}`, Macro-F1=`{d['statistical_theil_mk_loo']['macro_f1']:.4f}`.",
        f"- **GradientBoostingClassifier Comparison:** Accuracy=`{d['gb_comparison']['accuracy']:.4f}`, Macro-F1=`{d['gb_comparison']['macro_f1']:.4f}`.",
        "- **Takeaway:** The non-parametric statistical analyzer enforces explicit data-sufficiency rules and peer-comparison interpretability without relying on synthetic label memorization.",
    ]
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def _write_model_limitations_md(summary: Dict[str, object]) -> None:
    lines = [
        "# AQUATRACE Model Limitations & Scientific Caveats",
        "",
        "1. **100% Synthetic Prototype Data:** All 50 borewells, rainfall patterns, pumping curves, and 1,600 event labels are generated by a stochastic hydrogeological simulator. Strong or moderate performance on synthetic benchmarks does **not** prove real-world field accuracy or illegal extraction detection capability.",
        "2. **Pre-Recovery Classification Ceiling (Model B):** Excluding post-shutdown recovery measurements (`recovery_rate_m_per_hour`, `recovery_time_min`, `event_quality`) is mandatory to avoid future leakage at pump shutdown. Consequently, scenarios whose physical distinction appears primarily *after* pumping stops (such as `SLOW_RECOVERY`) cannot be separated cleanly from normal pumping at shutdown time—an honest physical limitation.",
        "3. **Authorization Ambiguity (Model B):** `SUSPICIOUS_UNVERIFIED` overlaps physically with `EXCESS_AUTHORIZED` and `NORMAL_AUTHORIZED`. Unusual telemetry alone must never be equated with proven illegal groundwater extraction.",
        "4. **Short-Term Recovery vs. Aquifer Recharge (Model C):** Model C predicts short-term borehole head recovery (`90%` of `maximum_drawdown_m` recovered), which reflects local wellbore storage and surrounding fracture equilibration—**not** seasonal or long-term aquifer recharge.",
        "5. **Right-Censoring Exclusion Bias (Model C):** Supervised quantile regressors are trained only on `COMPLETE` events (`PARTIAL_RECOVERY_CENSORED`, `DEGRADED_SENSOR`, and `NO_DRAWDOWN_DETECTED` events are excluded and tracked separately). In real operations, very slow recoveries may be disproportionately right-censored.",
        "6. **Cold-Start & Baseline Drift (Model A):** New borewells return `INSUFFICIENT_BASELINE` until calibrated with at least 15 normal operating days; seasonal water-level shifts can trigger false alarms on single-well detectors (`regional_decline_false_alarm_rate`), requiring Model D peer context.",
        "7. **Peer Independence Assumption (Model D):** Leave-one-out peer comparison assumes nearby registered wells share regional climate while remaining hydraulically independent. It cannot detect region-wide coordinated extraction without external piezometer or remote-sensing data.",
    ]
    (REPORTS_DIR / "model_limitations.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] Training all 4 AQUATRACE models...")
    train_a = train_anomaly_model(save_artifacts=True)
    train_b = train_event_classifier_model(save_artifacts=True)
    train_c = train_recovery_model(save_artifacts=True)
    train_d = train_seasonal_model(save_artifacts=True)

    print("[2/5] Evaluating Model A (Well Anomaly Detection)...")
    eval_a = evaluate_anomaly_model()

    print("[3/5] Evaluating Model B (Extraction Event Classification)...")
    eval_b = evaluate_event_classifier_model()

    print("[4/5] Evaluating Model C (Recovery Prediction) & Model D (Seasonal Analysis)...")
    eval_c = evaluate_recovery_model()
    eval_d = evaluate_seasonal_model()

    summary = {
        "training": {"model_A": train_a, "model_B": train_b, "model_C": train_c, "model_D": train_d},
        "model_A": eval_a,
        "model_B": eval_b,
        "model_C": eval_c,
        "model_D": eval_d,
    }

    _write_model_evaluation_md(summary)
    _write_model_comparison_md(summary)
    _write_model_limitations_md(summary)

    print("[5/5] Generating 7 evaluation visualizations...")
    generate_ml_visualizations(summary)

    elapsed = time.perf_counter() - t0
    print(f"[AQUATRACE] All models trained, evaluated, reported, and plotted in {elapsed:.1f}s.")
    print(json.dumps(
        {
            "model_A_chrono_iforest": eval_a["chronological_test"]["isolation_forest"],
            "model_A_chrono_mad": eval_a["chronological_test"]["mad_baseline"],
            "model_B_chrono_hgb": {
                k: v for k, v in eval_b["chronological_test"]["hist_gradient_boosting_primary"].items() if k not in ("confusion_matrix", "per_class", "labels")
            },
            "model_B_chrono_rf": {
                k: v for k, v in eval_b["chronological_test"]["random_forest"].items() if k not in ("confusion_matrix", "per_class", "labels")
            },
            "model_B_auth_ablation": {
                "without_auth": eval_b["authorization_status_ablation"]["without_auth_status_macro_f1"],
                "with_auth": eval_b["authorization_status_ablation"]["with_auth_status_macro_f1"],
            },
            "model_C_chrono_gbr": eval_c["chronological_test"]["gbr_quantile_median"],
            "model_C_chrono_physics": eval_c["chronological_test"]["physics_baseline"],
            "model_C_coverage": eval_c["chronological_test"]["prediction_interval_80pct"],
            "model_D_chrono_stat": {
                k: v for k, v in eval_d["chronological_test"]["statistical_theil_mk_loo"].items() if k not in ("confusion_matrix", "per_class")
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
