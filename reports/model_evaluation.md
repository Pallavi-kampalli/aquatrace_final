# AQUATRACE Model Evaluation Report (Synthetic Prototype)

> **PROVENANCE DISCLAIMER:** All models and metrics below were computed on **100% SYNTHETIC** prototype datasets (`data_source = SYNTHETIC`). These results do **not** establish real-world illegal groundwater extraction detection capability.

## Validation & Anti-Leakage Protocol
- **Chronological Split:** Train = `2025-01-01` to `2025-08-31` | Validation/Calibration = `2025-09-01` to `2025-10-31` | Untouched Test = `2025-11-01` to `2025-12-31`.
- **Grouped Event Validation:** Events never span train/test splits; hyperparameter tuning uses `StratifiedGroupKFold`/`GroupKFold` grouped by `well_id` on training data only.
- **Held-Out Well Validation:** 10 unseen borewells (2 per region) held out completely during training.
- **Held-Out Region Validation:** `TG_REG_WEST` (10 borewells) held out completely during training.

---

## Model A: Per-Well Behavioral Anomaly Detection
- **Primary Algorithm:** Isolation Forest (`models/anomaly_model.pkl`) + per-well Median/MAD baselines (`models/well_baselines.json`).
- **Training / Calibration Normal Observations:** `9,499` train normal rows, `2,376` held-out normal calibration rows.

| Split | Algorithm | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Chronological Test | Median/MAD Baseline | 0.9454 | 0.7716 | 0.5021 | 0.8440 | 0.6296 | 0.0497 |
| Chronological Test | Isolation Forest | 0.9421 | 0.8218 | 0.5990 | 0.8369 | 0.6982 | 0.0333 |
| Leave-Wells-Out (Calibrated) | Median/MAD Baseline | 0.9163 | 0.6482 | 0.2843 | 0.8507 | 0.4262 | 0.1345 |
| Leave-Wells-Out (Calibrated) | Isolation Forest | 0.9192 | 0.7625 | 0.2974 | 0.8657 | 0.4427 | 0.1284 |
| Leave-Region-Out (Calibrated) | Median/MAD Baseline | 0.9246 | 0.6381 | 0.2313 | 0.8532 | 0.3640 | 0.1431 |
| Leave-Region-Out (Calibrated) | Isolation Forest | 0.9314 | 0.7346 | 0.2848 | 0.8440 | 0.4259 | 0.1070 |
- **Uncalibrated unseen wells:** Returned `INSUFFICIENT_BASELINE` on 100% of test rows (`True`).
- **Regional decline false-alarm rate (single-well detector on `REGIONAL_SEASONAL_DECLINE`):** Isolation Forest = `0.6981`, MAD = `0.5472`.

---

## Model B: Extraction Event Classification
- **Primary Algorithm:** Calibrated `HistGradientBoostingClassifier` (`models/event_classifier.pkl`).
- **Strict Prediction-Time Exclusions:** `event_id`, `scenario_id`, `event_label`, `extraction_authorization_status`, `recovery_rate_m_per_hour`, `recovery_time_min`, `event_quality`, and all post-shutdown/future fields.
- **Split Sizes:** Train = `1048`, Val/Calib = `262`, Untouched Test = `290`.

| Split | Algorithm | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|
| Chronological Test | Dummy (Most Frequent) | 0.3586 | 0.0448 | 0.1250 | 0.0660 | 0.1893 |
| Chronological Test | Logistic Regression | 0.6552 | 0.6281 | 0.7329 | 0.6646 | 0.6111 |
| Chronological Test | RandomForestClassifier | 0.7448 | 0.7703 | 0.7743 | 0.7318 | 0.7219 |
| Chronological Test | HistGradientBoosting (Calibrated) | 0.8034 | 0.8140 | 0.8091 | 0.7994 | 0.7952 |
| Leave-Wells-Out | HistGradientBoosting (Calibrated) | 0.8531 | 0.8887 | 0.8098 | 0.8323 | 0.8449 |
| Leave-Region-Out | HistGradientBoosting (Calibrated) | 0.8333 | 0.8086 | 0.8033 | 0.8003 | 0.8248 |

- **Confidence Abstention (`INSUFFICIENT_EVIDENCE` when max prob < 0.42):** Abstained on `11` test events (`3.79%`); accuracy on accepted predictions = `0.8208`.
- **Probability Calibration (Chronological Test):** Uncalibrated HGB (Brier=`0.4038`, ECE=`0.1874`) vs. Calibrated HGB (Brier=`0.2939`, ECE=`0.0651`).
- **Authorization Status Ablation:** Without `extraction_authorization_status` Macro-F1 = `0.7994` vs. With field = `0.8904`.

### Per-Class Performance (Calibrated HistGradientBoosting, Chronological Test)

| Event Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `EXCESS_AUTHORIZED` | 0.6957 | 0.8421 | 0.7619 | 38 |
| `NORMAL_AUTHORIZED` | 0.8850 | 0.9615 | 0.9217 | 104 |
| `PUMP_STATUS_MISMATCH` | 1.0000 | 1.0000 | 1.0000 | 9 |
| `RAPID_DRAWDOWN` | 0.8261 | 1.0000 | 0.9048 | 19 |
| `REGIONAL_SEASONAL_DECLINE` | 0.8000 | 0.6667 | 0.7273 | 54 |
| `SENSOR_FAULT` | 1.0000 | 1.0000 | 1.0000 | 10 |
| `SLOW_RECOVERY` | 0.4815 | 0.5909 | 0.5306 | 22 |
| `SUSPICIOUS_UNVERIFIED` | 0.8235 | 0.4118 | 0.5490 | 34 |

---

## Model C: Groundwater Recovery Prediction
- **Primary Algorithm:** Three quantile `GradientBoostingRegressor` models (`alpha = 0.10, 0.50, 0.90`) with `log1p` target transformation (`models/recovery_model.pkl`).
- **90% Recovery Definition:** Minutes after pump shutdown to recover 90% of `maximum_drawdown_m` (`RECOVERY_THRESHOLD_FRACTION = 0.90`). Predicts short-term post-pumping equilibration, **not** long-term aquifer recharge.
- **Supervised Split Sizes (`COMPLETE` events only):** Train+Val = `1133`, Untouched Test = `259`; Excluded censored/fault/no-drawdown events = `208`.

| Split | Algorithm | MAE (min) | RMSE (min) | R2 |
|---|---|---:|---:|---:|
| Chronological Test | Physics Exponential Baseline | 25.293 | 40.558 | 0.7677 |
| Chronological Test | RandomForestRegressor | 26.886 | 40.143 | 0.7725 |
| Chronological Test | GBR Quantile (q50) | 25.158 | 39.861 | 0.7756 |
| Leave-Wells-Out | Physics Exponential Baseline | 26.660 | 48.554 | 0.6466 |
| Leave-Wells-Out | RandomForestRegressor | 33.895 | 50.565 | 0.6168 |
| Leave-Wells-Out | GBR Quantile (q50) | 29.129 | 49.757 | 0.6289 |
| Leave-Region-Out | Physics Exponential Baseline | 25.788 | 41.592 | 0.7292 |
| Leave-Region-Out | RandomForestRegressor | 28.926 | 42.975 | 0.7109 |
| Leave-Region-Out | GBR Quantile (q50) | 26.036 | 42.023 | 0.7236 |

- **Quantile Pinball Losses (Chronological Test):** q10=`5.334`, q50=`12.579`, q90=`8.945`.
- **80% Prediction Interval Coverage:** Empirical coverage = `69.88%` (target `80%`), mean interval width = `67.03 min`, nonnegative & ordered = `True`.
- **Censored Events Analysis:** `{'PARTIAL_RECOVERY_CENSORED': 121, 'DEGRADED_SENSOR': 64, 'NO_DRAWDOWN_DETECTED': 23}`.

---

## Model D: Seasonal & Regional Analysis
- **Primary Methods:** Theil-Sen slope estimator, Mann-Kendall trend test, leave-one-out regional peer comparison, rolling rainfall analysis, and minimum data sufficiency rules (`models/seasonal_model.pkl`, `models/seasonal_config.json`).

| Split | Method | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|
| Chronological Test | Statistical (Theil-Sen + MK + LOO Peers) | 0.8921 | 0.4444 | 0.8959 |
| Chronological Test | Optional GradientBoostingClassifier | 0.8751 | 0.4616 | 0.8896 |
| Leave-Wells-Out | Statistical (Theil-Sen + MK + LOO Peers) | 0.9036 | 0.7880 | 0.8979 |
| Leave-Region-Out | Statistical (Theil-Sen + MK + LOO Peers) | 0.9279 | 0.8348 | 0.9241 |

- **Regional Decline Misclassification as `LOCALIZED_ANOMALY`:** Statistical = `5.56%`, GBDT comparison = `18.52%`.