# AQUATRACE — Complete Inventory of Created Files & Deliverables

> **Provenance Notice:** All datasets, trained models, evaluation reports, and visualizations in this repository belong to a **100% SYNTHETIC** groundwater monitoring prototype (`data_source = SYNTHETIC`).

---

## 1. Synthetic Datasets & Metadata (`data/`)

| File | Size | Purpose & Contents |
|---|---:|---|
| [data/metadata/wells.csv](data/metadata/wells.csv) | 9,452 B | 50 independent synthetic borewells across 5 hypothetical Telangana regions (`10` wells/region), with diverse depths, aquifer types, recovery rates, limits, and flow-meter flags. |
| [data/metadata/dataset_dictionary.csv](data/metadata/dataset_dictionary.csv) | 10,676 B | 81 column-level schema definitions covering data types, units, origins (`raw_sensor_reading`, `calculated_feature`, `metadata`, `simulation_label`), and descriptions. |
| [data/raw/well_monitoring.csv](data/raw/well_monitoring.csv) | 185,814,292 B | Dataset 1 (`1,914,128` rows): 12-month ISO 8601 time series (`2025-01-01` to `2025-12-31`, 15-min baseline + 5-min/1-min event windows) with water levels, pump status/current, repeated daily rainfall, and sensor status. |
| [data/processed/well_fingerprint.csv](data/processed/well_fingerprint.csv) | 2,125,580 B | Dataset 2 (`18,250` rows): Daily per-well behavioral features derived strictly from Dataset 1 (resting levels, drawdown, recovery rate/time, pump duration, sessions, deviation scores, quality flags). |
| [data/processed/seasonal_groundwater.csv](data/processed/seasonal_groundwater.csv) | 1,914,298 B | Dataset 3 (`18,250` rows): Daily causal rainfall (`daily`, `rolling_7_day`, `monthly`, `cumulative_30_day`), Telangana seasonal periods, regional trend, leave-one-out peer depth/count, and decline indicators. |
| [data/events/extraction_recovery_events.csv](data/events/extraction_recovery_events.csv) | 327,011 B | Dataset 4 (`1,600` rows): Labelled extraction & recovery events across 8 scenario classes (`40/12/12/12/8/8/4/4%`) with time-series-derived drawdown and 90% recovery metrics. |

---

## 2. Simulation & Feature Engineering Modules (`src/`)

| File | Size | Purpose |
|---|---:|---|
| [src/__init__.py](src/__init__.py) | 58 B | Package marker for `src`. |
| [src/config.py](src/config.py) | 5,083 B | Central constants: paths, `DEFAULT_SEED=42`, `RECOVERY_THRESHOLD_FRACTION=0.90`, chronological split dates, 5 Telangana synthetic regions, 5 aquifer categories, and forbidden leakage columns. |
| [src/simulation/__init__.py](src/simulation/__init__.py) | 39 B | Package marker for `src.simulation`. |
| [src/simulation/groundwater_dynamics.py](src/simulation/groundwater_dynamics.py) | 24,945 B | Generates independent borewell population, Telangana seasonal climate with lagged gamma-kernel recharge, regional stress windows, localized anomalies, and variable-cadence well time series. |
| [src/simulation/scenario_generator.py](src/simulation/scenario_generator.py) | 15,108 B | Schedules the 1,600 labelled events across 8 overlapping classes plus routine daily baseline pumping sessions. |
| [src/simulation/generate_dataset.py](src/simulation/generate_dataset.py) | 18,136 B | Reproducible CLI entrypoint (`python -m src.simulation.generate_dataset --seed 42`) producing all CSVs and `dataset_dictionary.csv`. |
| [src/processing/__init__.py](src/processing/__init__.py) | 57 B | Package marker for `src.processing`. |
| [src/processing/fingerprint_features.py](src/processing/fingerprint_features.py) | 10,989 B | Derives `well_fingerprint.csv` daily metrics and per-well training-period baseline deviation scores from `well_monitoring.csv`. |
| [src/processing/seasonal_features.py](src/processing/seasonal_features.py) | 6,265 B | Verifies well-date rainfall consistency without summing repeated readings, computes daily/7-day/30-day/monthly rainfall, and calculates leave-one-out regional peer context. |
| [src/processing/event_extraction.py](src/processing/event_extraction.py) | 7,404 B | Extracts physical pre-pumping resting levels, drawdown, and 90% recovery metrics directly from `well_monitoring.csv` for `extraction_recovery_events.csv`. |

---

## 3. ML Training, Evaluation & Validation Modules (`src/training/`, `src/evaluation/`)

| File | Size | Purpose |
|---|---:|---|
| [src/training/__init__.py](src/training/__init__.py) | 40 B | Package marker for `src.training`. |
| [src/training/train_anomaly.py](src/training/train_anomaly.py) | 12,576 B | **Model A:** Per-well Median/MAD-normalized `IsolationForest` + MAD baseline (`WellAnomalyDetector`), with unseen-well `calibrate_well()` and `INSUFFICIENT_BASELINE` handling. |
| [src/training/train_event_classifier.py](src/training/train_event_classifier.py) | 15,452 B | **Model B:** Tuned, sigmoid-calibrated `HistGradientBoostingClassifier` (`EventClassifierBundle`) + `RandomForestClassifier` comparison using strictly prediction-time (pre-recovery) features and confidence abstention (`INSUFFICIENT_EVIDENCE`). |
| [src/training/train_recovery.py](src/training/train_recovery.py) | 13,009 B | **Model C:** Three quantile `GradientBoostingRegressor` models (`q10`, `q50`, `q90`) with `log1p` transform (`RecoveryQuantileBundle`), `RandomForestRegressor`, and physics exponential baseline using shutdown-time features only. |
| [src/training/train_seasonal.py](src/training/train_seasonal.py) | 15,646 B | **Model D:** Statistical `SeasonalRegionalAnalyzer` (Theil-Sen slope, Mann-Kendall trend test, leave-one-out regional peer comparison, rolling rainfall, data sufficiency rules) + optional `GradientBoostingClassifier` benchmark. |
| [src/evaluation/__init__.py](src/evaluation/__init__.py) | 73 B | Package marker for `src.evaluation`. |
| [src/evaluation/leakage_checks.py](src/evaluation/leakage_checks.py) | 7,577 B | Programmatic guards blocking forbidden/post-recovery features and verifying chronological, Leave-Wells-Out, and Leave-One-Region-Out split disjointness. |
| [src/evaluation/data_validation.py](src/evaluation/data_validation.py) | 17,448 B | 16 automated data integrity, physics, pump-current, flow-meter, time-series agreement, and anti-leakage checks; writes `data_quality_report.md` and `dataset_summary.md`. |
| [src/evaluation/evaluate_anomaly.py](src/evaluation/evaluate_anomaly.py) | 6,604 B | Chronological, Leave-Wells-Out, and Leave-Region-Out evaluation for Model A (vs. MAD baseline and regional-decline false-alarm rate). |
| [src/evaluation/evaluate_event_classifier.py](src/evaluation/evaluate_event_classifier.py) | 8,234 B | Chronological, LWO, and LRO evaluation for Model B, including baselines, calibration (Brier/ECE), abstention, and authorization-status ablation. |
| [src/evaluation/evaluate_recovery.py](src/evaluation/evaluate_recovery.py) | 5,294 B | Chronological, LWO, and LRO evaluation for Model C (MAE, RMSE, $R^2$, pinball losses, 80% interval coverage, and separate censored-event analysis). |
| [src/evaluation/evaluate_seasonal.py](src/evaluation/evaluate_seasonal.py) | 4,326 B | Chronological, LWO, and LRO evaluation for Model D statistical analyzer vs. GBDT benchmark. |
| [src/evaluation/visualizations.py](src/evaluation/visualizations.py) | 16,198 B | Generates the 7 ML evaluation plots (`01_anomaly_detection_results.png` through `07_model_comparison.png`). |
| [src/evaluation/evaluate_models.py](src/evaluation/evaluate_models.py) | 20,697 B | Master script training all 4 models, running all 4 evaluations, writing `model_evaluation.md` / `model_comparison.md` / `model_limitations.md`, and rendering plots. |

---

## 4. Saved Model Artifacts (`models/`)

| File | Size | Contents |
|---|---:|---|
| [models/anomaly_model.pkl](models/anomaly_model.pkl) | 7,164,397 B | Serialized `WellAnomalyDetector` (Isolation Forest pipeline, Median/MAD baselines, held-out normal thresholds, metadata, version). |
| [models/well_baselines.json](models/well_baselines.json) | 48,674 B | Per-well Median & scaled MAD baseline parameters and observation counts for all 50 borewells. |
| [models/event_classifier.pkl](models/event_classifier.pkl) | 8,151,932 B | Serialized `EventClassifierBundle` (calibrated HGB, uncalibrated HGB, comparison RF, feature schema, confidence threshold). |
| [models/recovery_model.pkl](models/recovery_model.pkl) | 6,311,373 B | Serialized `RecoveryQuantileBundle` (`q10`, `q50`, `q90` GBR models, RF, physics baseline, `log1p` config). |
| [models/seasonal_model.pkl](models/seasonal_model.pkl) | 1,091,446 B | Pickled dictionary containing `SeasonalRegionalAnalyzer`, comparison `GradientBoostingClassifier`, version, and metadata. |
| [models/seasonal_config.json](models/seasonal_config.json) | 1,582 B | Statistical thresholds, minimum window/peer sufficiency parameters, and per-well peer baselines. |

---

## 5. Automated Tests & Smoke Tests (`tests/`, root)

| File | Size | Purpose |
|---|---:|---|
| [tests/test_seasonal_rainfall.py](tests/test_seasonal_rainfall.py) | 5,962 B | 4 `pytest` unit tests verifying repeated rainfall is never summed, inconsistent well-date rainfall raises `ValueError`, and rolling 7d/30d/monthly totals match. |
| [tests/test_models_and_leakage.py](tests/test_models_and_leakage.py) | 15,177 B | 7 `pytest` unit & integration tests covering training routines, fresh-process loading, unknown/insufficient-baseline handling, missing features, recovery quantile constraints, seasonal sufficiency, and leakage guards. |
| [run_model_smoke_tests.py](run_model_smoke_tests.py) | 12,037 B | Debugged software execution smoke test runner across all 4 models (loading, feature availability, inference, output schemas, probability sums, non-negativity, independent error handling). |
| [reports/smoke_test/anomaly_predictions.csv](reports/smoke_test/anomaly_predictions.csv) | 1,223,821 B | Smoke-test inference output from Model A (`15,258` rows). |
| [reports/smoke_test/event_predictions.csv](reports/smoke_test/event_predictions.csv) | 170,519 B | Smoke-test inference output from Model B (`1,600` rows). |
| [reports/smoke_test/recovery_predictions.csv](reports/smoke_test/recovery_predictions.csv) | 29,463 B | Smoke-test inference output from Model C (`1,392` rows). |
| [reports/smoke_test/seasonal_predictions.csv](reports/smoke_test/seasonal_predictions.csv) | 1,338,506 B | Smoke-test inference output from Model D (`18,250` rows). |

---

## 6. Reports & Visualizations (`reports/`)

### Markdown Reports
- [reports/dataset_summary.md](reports/dataset_summary.md) (`1,515 B`) — Well population, aquifer mix, and scenario/quality counts.
- [reports/data_quality_report.md](reports/data_quality_report.md) (`3,456 B`) — Results of all 16 automated validation checks and column missingness audit.
- [reports/model_evaluation.md](reports/model_evaluation.md) (`7,028 B`) — Held-out chronological, Leave-Wells-Out, and Leave-Region-Out metrics across all 4 models.
- [reports/model_comparison.md](reports/model_comparison.md) (`2,326 B`) — Primary models vs. statistical/ML baselines and authorization-status ablation.
- [reports/model_limitations.md](reports/model_limitations.md) (`2,215 B`) — Scientific caveats, synthetic limitations, censoring bias, and pre-recovery ceilings.
- [reports/model_evaluation_audit.md](reports/model_evaluation_audit.md) (`18,286 B`) — Rigorous methodology audit covering split isolation, missing metrics (confusion matrices, MedAE, seasonal FPR), `actual_volume_litres` shortcut findings, label independence, weaknesses, gaps, and recommendations.

### Visualizations (`reports/visualizations/`)
- **Dataset & Exploratory Plots (from initial dataset pipeline):**
  - `01_water_level_timeseries.png` (`431,258 B`)
  - `02_pump_status_overlaid.png` (`101,465 B`)
  - `03_drawdown_recovery_curves.png` (`159,718 B`)
  - `04_fingerprint_comparison.png` (`112,920 B`)
  - `05_seasonal_trends_by_region.png` (`217,711 B`)
  - `06_regional_vs_localized_anomaly.png` (`306,484 B`)
  - `07_event_class_distribution.png` (`73,002 B`)
  - `08_actual_vs_predicted_recovery.png` (`200,688 B`)
  - `09_confusion_matrix_and_model_perf.png` (`171,488 B`)
- **ML Evaluation Plots (from `src/evaluation/visualizations.py`):**
  - `01_anomaly_detection_results.png` (`88,055 B`)
  - `02_event_classification_confusion_matrix.png` (`167,235 B`)
  - `03_recovery_actual_vs_predicted.png` (`152,221 B`)
  - `04_recovery_prediction_intervals.png` (`152,862 B`)
  - `05_seasonal_regional_trends.png` (`324,860 B`)
  - `06_feature_importance.png` (`113,363 B`)
  - `07_model_comparison.png` (`99,577 B`)

---

## 7. Root Documentation & External Inspection Files

- [README.md](README.md) (`17,627 B`) — Complete project documentation, dataset schemas, hydrogeological assumptions, reproducibility commands, and real-telemetry transition plan.
- [requirements.txt](requirements.txt) (`79 B`) — Python package requirements (`numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`).
- [PROJECT_INVENTORY.md](PROJECT_INVENTORY.md) — This inventory document.

> **Note on other root files:** `inspect_feature_pipeline.py`, `inspect_models.py`, `inspect_predict_code.py`, and `inspect_test_requirements.py` also exist in the repository root; those were added externally outside our creation steps and were left untouched.
