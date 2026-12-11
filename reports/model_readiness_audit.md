# AQUATRACE — Complete ML Model & Hardware Readiness Audit

**Audit Date:** 2026-12-11  
**Target Hardware Architecture:** ESP32 + HC-SR04 ultrasonic water-level sensor + ZJ-S201 water-flow sensor + INA219 current/voltage sensor + 12V DC pump + single physical container (registered pump extraction, separate unmonitored manual outlet, controlled refill).  
**Non-Modification Guarantee:** Zero source files, saved models, or datasets were modified, retrained, or regenerated during this audit.

---

## Executive Readiness Summary

| Component | Status | Software / Synthetic Verification | Real-Hardware Readiness |
|---|---|---|---|
| **Model A** (`WellAnomalyDetector`, Isolation Forest) | **`IMPLEMENTED_BUT_NOT_VALIDATED`** | Implemented & tested on synthetic daily borewell fingerprints (`ROC-AUC = 0.9421`, `F1 = 0.6982`). | **Not ready:** expects 10 daily borewell metrics; lacks INA219 voltage/power and ZJ-S201 flow; flags sensor faults as anomalies. |
| **Model B** (`EventClassifierBundle`, HistGradientBoosting) | **`IMPLEMENTED_BUT_NOT_VALIDATED`** | Implemented & tested on 8 synthetic borewell event classes (`Macro-F1 = 0.7994`). | **Not ready:** training classes do not match the 5 hardware states (`Normal resting`, `Registered extraction`, `Unmonitored extraction`, `Simultaneous extraction`, `Recovery`); uses aquifer/regional/quota fields absent on rig. |
| **Model C** (`RecoveryQuantileBundle`, Quantile GBR) | **`IMPLEMENTED_BUT_NOT_VALIDATED`** | Implemented & tested on `COMPLETE` synthetic events (`MAE = 25.16 min`, `69.88%` coverage). | **Not ready:** models aquifer fracture equilibration using `aquifer_type`, `typical_recovery_rate_m_per_hour`, and regional context rather than controlled container refill. |
| **Model D** (`SeasonalRegionalAnalyzer` & Monthly Analyzer) | **`IMPLEMENTED_AND_TESTED`** | Tested on synthetic daily data & `133` real Telangana manual stations (`2007–2020`). | **Intentionally separate:** historical/regional groundwater trend component; must **not** be coupled into live single-container extraction detection. |
| **Physics Water-Balance Detection** ($Q_{\text{hidden}}$) | **`NOT_IMPLEMENTED`** | No water-balance equations or sensor-fusion filters exist in the repository. | **Missing core layer:** required before benchtop unmonitored extraction detection can operate reliably. |

> **Provenance Guard:** Synthetic test accuracy does **not** establish real-world or physical-prototype detection accuracy. Real Telangana Ground Water Department datasets (`data_source = REAL_TELANGANA_GWD`) remain strictly separated from synthetic and hardware pipelines.

---

## 1. Repository Inventory & Dependency Map

### Module Inventory
- **Configuration & Package Roots:** `src/config.py`, `requirements.txt`, `.gitignore`, `README.md`, `PROJECT_INVENTORY.md`.
- **Synthetic Data Generation (`src/simulation/`):** `groundwater_dynamics.py`, `scenario_generator.py`, `generate_dataset.py`.
- **Synthetic Feature Processing (`src/processing/`):** `fingerprint_features.py`, `seasonal_features.py`, `event_extraction.py`.
- **Real Telangana Pipeline (`src/real_telangana/`):** `profile_datasets.py`, `clean_datasets.py`, `investigate_quality.py`, `feature_prep.py`, `monthly_features.py`, `monthly_trend_analyzer.py`, `generate_reports.py`, `generate_reliability_and_model_d_reports.py`.
- **ML Training (`src/training/`):** `train_anomaly.py`, `train_event_classifier.py`, `train_recovery.py`, `train_seasonal.py`.
- **Evaluation & Validation (`src/evaluation/`):** `leakage_checks.py`, `data_validation.py`, `evaluate_anomaly.py`, `evaluate_event_classifier.py`, `evaluate_recovery.py`, `evaluate_seasonal.py`, `evaluate_models.py`, `visualizations.py`.
- **Saved Artifacts (`models/`):** `anomaly_model.pkl`, `well_baselines.json`, `event_classifier.pkl`, `recovery_model.pkl`, `seasonal_model.pkl`, `seasonal_config.json`.
- **Inference / Smoke & Inspection Scripts (Root):** `run_model_smoke_tests.py` (batch CSV smoke test only), plus standalone inspection utilities (`inspect_models.py`, `inspect_predict_code.py`, `inspect_feature_pipeline.py`, `inspect_test_requirements.py`).
- **Tests (`tests/`):** `test_models_and_leakage.py`, `test_real_telangana.py`, `test_seasonal_rainfall.py`, `test_telangana_investigation.py`, `test_telangana_monthly_analyzer.py`.
- **Backend / API / Dashboard / Hardware Firmware Modules:** **NONE PRESENT** (verified via full-repo search; zero FastAPI, Flask, Streamlit, ESP32, HC-SR04, ZJ-S201, INA219, or `Q_hidden` modules exist).

### Dependency Map
```text
[Synthetic Track — 100% SYNTHETIC]
  src/config.py
    ├─► src/simulation/* ──► data/raw/well_monitoring.csv + data/metadata/wells.csv
    ├─► src/processing/* ──► well_fingerprint.csv, seasonal_groundwater.csv, extraction_recovery_events.csv
    ├─► src/training/train_anomaly.py ──► models/anomaly_model.pkl + models/well_baselines.json
    ├─► src/training/train_event_classifier.py ──► models/event_classifier.pkl
    ├─► src/training/train_recovery.py ──► models/recovery_model.pkl
    ├─► src/training/train_seasonal.py ──► models/seasonal_model.pkl + models/seasonal_config.json
    ├─► src/evaluation/evaluate_*.py + data_validation.py ──► reports/*.md + reports/visualizations/*.png
    └─► run_model_smoke_tests.py ──► reports/smoke_test/*_predictions.csv

[Real Telangana Track — REAL_TELANGANA_GWD (Strictly Separate)]
  gwl_manual_quarterly_*.csv + gwl_tel_6_hourly_*.csv
    └─► data/real_telangana/raw/* ──► clean_datasets.py ──► telangana_manual_clean.csv, telangana_telemetry_clean.csv
          ├─► investigate_quality.py + generate_*reports.py ──► reports/telangana/*_reliability*.md/.csv
          └─► monthly_features.py + monthly_trend_analyzer.py (reuses get_seasonal_period, mann_kendall_test)
                ──► reports/telangana/monthly_trend_analysis.md + visualizations/*.png
```

### Unused / Standalone / Disconnected Modules
- `src/real_telangana/feature_prep.py` is tested by `tests/test_real_telangana.py`, while `monthly_trend_analyzer.py` relies on `monthly_features.py` instead (mild duplication of seasonal/Mann-Kendall wrappers across both).
- `inspect_models.py`, `inspect_predict_code.py`, `inspect_feature_pipeline.py`, and `inspect_test_requirements.py` are standalone diagnostic scripts at root not wired into `src/` or `tests/`.
- `src/evaluation/visualizations.py` overwrote only the 7 ML plot names while leaving 9 earlier exploratory plots in `reports/visualizations/` (two parallel plot sets coexist).

---

## 2. Existing Architecture Assessment

The repository implements an offline, batch CSV simulation-and-ML prototype built around 50 synthetic Telangana borewells (`AQW-001`..`AQW-050`) sampled primarily at 15-minute intervals, alongside an isolated historical trend branch for real Telangana GWD records (`1,024` manual stations, `16` telemetry stations). There is **no** streaming ingestion layer, **no** real-time sliding-window feature buffer, **no** REST/MQTT/serial ESP32 listener, and **no** physical water-balance engine.

---

## 3. Model A Readiness Assessment (`WellAnomalyDetector`)

- **How Normal Behaviour Is Learned:** Trains on `9,499` verified normal daily fingerprints (`BASELINE_NORMAL` & `NORMAL_AUTHORIZED`, excluding `SENSOR_DEGRADED`) in `2025-01-01`..`2025-08-31`.
- **Well-Specific Fingerprints & Unseen Wells:** Computes per-well `median` and scaled `MAD` (`1.4826 * MAD`, floored by `FEATURE_MAD_FLOORS`) saved in `models/well_baselines.json`. Supports new wells via explicit `calibrate_well(well_id, normal_obs_df)` requiring `>= 15` (`MIN_BASELINE_DAYS`) normal days; unknown/under-calibrated wells return `INSUFFICIENT_BASELINE`.
- **Schema & Preprocessing Reuse:** Training and inference enforce the exact 10 `ANOMALY_FEATURES` + `well_id`; per-well Median/MAD normalization, `SimpleImputer(constant=0.0)`, `IsolationForest`, and `95th`-percentile `Sep–Oct` thresholds are packaged in `models/anomaly_model.pkl`.
- **Sensor Faults & Missing Values:** **Critical Defect:** `SENSOR_FAULT` days are labeled positive anomalies (`ANOMALY_EVENT_LABELS`), so sensor glitches trigger `ANOMALOUS` alerts indistinguishable from unauthorized extraction. Additionally, `69.81%` of `REGIONAL_SEASONAL_DECLINE` days trigger false alarms. Missing features require `>= 2` valid features/row and impute missing normalized dimensions to `0.0` (median).
- **Evaluation:** Evaluated on chronological `Nov–Dec` (`F1 = 0.6982`, `FPR = 0.0333`), Leave-Wells-Out (`F1 = 0.4427`), and Leave-Region-Out (`F1 = 0.4259`, overlapping Apr–Aug months on disjoint wells).
- **Hardware Schema Compatibility:** **Incompatible without redesign.** Expects *daily* borewell aggregates (`drawdown_m`, `maximum_drawdown_m`, `drawdown_rate_m_per_hour`, `recovery_rate_m_per_hour`, `pump_duration_min`, `pumping_sessions_per_day`, `average_pump_current_a`) rather than high-rate (e.g. 1–10 s) ESP32 window features; lacks INA219 `voltage`/`pump_power` and ZJ-S201 `flow_rate`/`volume`.

---

## 4. Model B Readiness Assessment (`EventClassifierBundle`)

- **Labels & Scenarios:** Trained on 8 synthetic scenarios (`NORMAL_AUTHORIZED`, `EXCESS_AUTHORIZED`, `SUSPICIOUS_UNVERIFIED`, `REGIONAL_SEASONAL_DECLINE`, `RAPID_DRAWDOWN`, `SLOW_RECOVERY`, `SENSOR_FAULT`, `PUMP_STATUS_MISMATCH`).
- **Feature Selection, Imbalance & Calibration:** Uses 23 prediction-time features (`class_weight='balanced'`), `StratifiedGroupKFold` tuning on Train, sigmoid calibration on Val (`ECE = 0.0651`), and hardcoded `confidence_threshold = 0.42` (`INSUFFICIENT_EVIDENCE`). Excludes `event_id`, `scenario_id`, `event_label`, `extraction_authorization_status`, and post-event recovery measurements.
- **Leakage / Shortcut Note:** `has_actual_volume` is informatively missing across synthetic classes (`73.3%` present on `NORMAL_AUTHORIZED` vs. `32.8%` on `SUSPICIOUS_UNVERIFIED`).
- **Sensor Faults vs. Suspicious Extraction:** Distinguishes `SENSOR_FAULT` (`F1 = 1.0000`) via `event_sensor_ok_fraction`—a synthetic `sensor_status` flag (`OK`/`OUTLIER_SPIKE`/`DRIFT_SUSPECTED`) that does **not** exist on raw hardware streams unless built via explicit sensor health logic.
- **Capability for the 5 Hardware Scenarios:** **CANNOT classify them.**
  1. `Normal resting`: Not a class in Model B (classifier only evaluates completed pumping events).
  2. `Registered extraction`: Partially analogous to `NORMAL_AUTHORIZED`, but relies on synthetic `authorized_volume_litres`, `aquifer_type`, `regional_groundwater_trend_m`, and `nearby_well_average_depth_m`.
  3. `Unmonitored extraction`: Only *pumping-relay* events are extracted; a manually opened unmonitored outlet with pump OFF (`Q_registered == 0`, `I ≈ 0`) is never represented unless mapped to `PUMP_STATUS_MISMATCH` (`pump_status=='OFF'` with high current, which assumes the *pump* ran!).
  4. `Simultaneous extraction`: **Absent** from training data (registered pump ON + unmonitored manual outlet open simultaneously).
  5. `Recovery`: **Absent** as a target class (recovery is excluded from Model B's scope).

---

## 5. Model C Readiness Assessment (`RecoveryQuantileBundle`)

- **Recovery Definition & Target:** Predicts **recovery time (`recovery_time_min`)**—minutes after `event_end_time` to recover `90%` of `maximum_drawdown_m` toward `pre_pumping_resting_level_m`—via three `GradientBoostingRegressor(loss='quantile')` models (`q10`, `q50`, `q90`) with `log1p` transform.
- **Splits & Uncertainty:** Uses `1,392` `COMPLETE` events (`1,133` Train+Val, `259` `Nov–Dec` Test; excludes `208` censored/fault/no-drawdown events). Empirical `q10–q90` coverage is `69.88%` (below `80%` target due to right-censoring bias); `PhysicsRecoveryBaseline` achieves lower chronological MedAE (`15.321` vs. `15.720 min`) and better Leave-Wells-Out MAE (`26.660` vs. `29.129 min`).
- **Leakage:** Zero post-shutdown event measurements in features; lags seasonal context by 1 day.
- **Hardware Prototype Compatibility:** **Low direct compatibility.** Relies on static borewell hydrogeology (`aquifer_type`, `typical_recovery_rate_m_per_hour`, `well_depth_m`) and regional peer/rainfall context (`nearby_well_average_depth_m`, `regional_groundwater_trend_m`, `cumulative_30_day_rainfall_mm`). A single container recovers via **controlled refill ($Q_{\text{in}}$)** rather than natural aquifer equilibration.

---

## 6. Model D & Experimental Telangana Monthly Analyzer Status

- **Model D (`src/training/train_seasonal.py`, `models/seasonal_model.pkl`):** `IMPLEMENTED_AND_TESTED` on synthetic daily regional data (`SeasonalRegionalAnalyzer`, 21-day window, `>= 10` obs, `>= 4` regional peers). Completely separate from live single-well/container extraction detection.
- **Experimental Monthly Trend Analyzer (`src/real_telangana/monthly_trend_analyzer.py`):** `IMPLEMENTED_AND_TESTED` on `133` zero-free real Telangana manual stations (`2007–2020`, `rainfall_enabled = False`). Outputs neutral measured-value trends (`INCREASING_MEASURED_VALUE`: `64`, `NO_SIGNIFICANT_TREND`: `51`, `DECREASING_MEASURED_VALUE`: `18`) and descriptive-only district summaries; explicitly **does not** emit depletion or illegal-extraction labels.
- **Separation Confirmed:** Real Telangana datasets are never mixed with synthetic or hardware streams.

---

## 7. Physics-Based Detection Status ($Q_{\text{hidden}}$)

**Status:** **`NOT_IMPLEMENTED`**

The repository does **not** implement:
$$Q_{\text{hidden}} = Q_{\text{in}} - Q_{\text{registered}} - A \frac{dh}{dt} \qquad \text{(and for } Q_{\text{in}} = 0:\; Q_{\text{hidden}} = -A \frac{dh}{dt} - Q_{\text{registered}}\text{)}$$

| Physics Requirement | Current Status & Gap |
|---|---|
| **Unit Conversions** | Missing. Needs consistent SI conversion: HC-SR04 distance (`cm`/`mm` -> `m`), $A$ (`m²` or `L/cm`), ZJ-S201 flow (`L/min` -> `m³/s` or `L/s`), $dh/dt$ (`m/s`). |
| **Container Geometry $A$** | Missing. Requires measured container cross-sectional area $A(h)$ (constant if cylindrical, calibrated table if irregular). |
| **Water-Level Sign Convention** | **Critical mismatch risk:** Synthetic data uses `water_level_depth_m` (depth *below* reference, positive downward), whereas height $h = H_{\text{sensor}} - d_{\text{HC-SR04}}$ increases *upward*. Using depth directly in $-A\,dh/dt$ inverts the sign of $Q_{\text{hidden}}$. |
| **Flow-Meter Calibration** | Missing. ZJ-S201 requires empirical pulse-per-litre ($K$-factor) calibration across pump flow rates, plus deadband/minimum pulse-rate cutoff. |
| **Refill Handling ($Q_{\text{in}}$)** | Missing. Controlled refill must be measured or flagged (`refill_active`), otherwise $Q_{\text{in}} > 0$ creates negative residuals (`Q_hidden < 0`). |
| **Noise Filtering** | Missing. Raw HC-SR04 readings exhibit acoustic jitter/ripple; differentiating raw $h(t)$ amplifies noise. Requires rolling median / EMA / Savitzky-Golay smoothing before $dh/dt$. |
| **Residual Uncertainty & Negative Residuals** | Missing. Needs uncertainty band $\sigma_{Q_{\text{hidden}}} = \sqrt{\sigma_{Q_{\text{reg}}}^2 + (A\,\sigma_{dh/dt})^2 + (\frac{dh}{dt}\sigma_A)^2}$ and persistence gating ($Q_{\text{hidden}} > k\,\sigma$ over $\Delta t$) before alerting; negative residuals indicate unmeasured inflow, meter over-registration, or slosh rather than extraction. |

---

## 8. Hardware Feature Compatibility Matrix

| Hardware Signal / Derived Feature | Availability on Rig | Model A | Model B | Model C | Model D | Physics $Q_{\text{hidden}}$ | Notes / Calibration Needed |
|---|---|---|---|---|---|---|---|
| Ultrasonic distance (`HC-SR04`) | Raw hardware | Indirect | Indirect | Indirect | N/A | Required | Needs mount height $H_{\text{sensor}}$ & spike filtering |
| Calculated water level (`h` or depth) | Derived (`H - d`) | Partial (daily) | Partial (event) | Partial (start) | N/A | Required | Sign convention must match (`h` up vs depth down) |
| INA219 current (`A`) | Raw hardware | Partial (daily avg) | Partial (event avg) | Unused | N/A | Diagnostics | Needs shunt calibration & idle noise threshold |
| INA219 voltage (`V`) & Pump power (`W`) | Raw / Derived | **Unused** | **Unused** | **Unused** | N/A | Diagnostics | Not in any existing model schema |
| Flow sensor pulses & Registered flow (`ZJ-S201`) | Raw / Derived | **Unused** | **Unused** (uses volume) | **Unused** | N/A | **Required** | Needs empirical pulse-to-L/min $K$-factor calibration |
| Integrated registered volume (`L`) | Derived | Unused | Used (`actual_volume_litres`) | Unused | N/A | Optional | Requires time-integration of calibrated flow |
| Level change & Drawdown rate | Derived | Daily only | Event-level | Event-level | N/A | **Required ($dh/dt$)** | Must smooth HC-SR04 before differentiating |
| Drawdown acceleration ($d^2h/dt^2$) | Derived | **Unused** | **Unused** | **Unused** | N/A | Optional | High noise sensitivity; needs heavy smoothing |
| Pump status (`ON`/`OFF`) & Runtime | Derived (relay/INA219) | Daily count/min | Event fraction/min | Event min | N/A | State gating | Infer safely from INA219 current + relay state |
| Rolling level / flow / current stats | Derived (short window) | Daily std only | **Unused** | **Unused** | N/A | **Required** | Needed for short-window hardware denoising & ML |
| Recovery rate (`m/hr`) | Derived (post-stop) | Daily only | Excluded (leakage) | Excluded (target) | N/A | Refill check | Controlled refill rate $Q_{\text{in}}/A$, not aquifer |

---

## 9. Existing Test Suite Results (Task 8)

- **Command Executed:** `python -m pytest -v`
- **Outcome:** **`24 passed, 0 failed`** in `162.05s` (`0:02:42`).
  - `tests/test_models_and_leakage.py`: `7 passed` (includes `test_saved_artifacts_load_in_fresh_python_process` verifying all 4 `.pkl` + 2 `.json` artifacts load and `test_target_and_post_recovery_leakage_prevention`).
  - `tests/test_real_telangana.py`: `5 passed`.
  - `tests/test_seasonal_rainfall.py`: `4 passed`.
  - `tests/test_telangana_investigation.py`: `3 passed`.
  - `tests/test_telangana_monthly_analyzer.py`: `5 passed`.
- **Warnings (`6,399` total, `0` errors):**
  - `1 × PytestRemovedIn10Warning` from `anyio` (`_pytest.python.CallSpec2`).
  - `6,398 × DeprecationWarning` from `joblib/numpy_pickle.py:207` (`Setting the shape on a NumPy array has been deprecated in NumPy 2.5`) during `joblib.load()`.
- **Inference Execution:** Verified via `test_anomaly_unknown_well_insufficient_baseline_and_calibration`, `test_event_classifier_schema_missing_features_and_abstention`, `test_recovery_prediction_schema_constraints_and_missing_handling`, `test_seasonal_data_sufficiency_and_outputs`, and prior `python run_model_smoke_tests.py` (`4/4` models passed on synthetic frames).

---

## 10. Missing Functionality & Critical Defects

### Missing Functionality
1. **Physics-Based Water-Balance Engine ($Q_{\text{hidden}}$)** with container geometry $A$, ZJ-S201 $K$-factor calibration, refill $Q_{\text{in}}$ handling, and uncertainty-bounded residual alerting.
2. **Hardware Telemetry Ingestion & Windowing Layer** (ESP32 serial/MQTT/HTTP ingestion, timestamped ring buffer, HC-SR04 outlier/median filtering, INA219 power calculation).
3. **Sensor Health & Fault Diagnostics Module** (detecting frozen/out-of-range HC-SR04, disconnected INA219, or stalled-flow ZJ-S201 anomalies *before* running ML inference).
4. **Hardware-Schema ML Models** trained on labelled physical container runs covering all 5 prototype states (`Normal resting`, `Registered extraction`, `Unmonitored extraction`, `Simultaneous extraction`, `Recovery`).

### Critical Defects for Hardware Transition
1. **Model A Flags Sensor Faults as Extraction Anomalies:** Training evaluation labels `SENSOR_FAULT` as positive anomaly (`is_anomaly = 1`), and there is no pre-filter separating hardware sensor dropouts/spikes from water-level drops.
2. **Height vs. Depth Sign Inversion Hazard:** Existing models assume depth-below-reference (positive = lower water level), whereas container water-balance requires height above bottom (or explicit sign inversion).
3. **Model B Class & Feature Mismatch:** Cannot represent `Normal resting`, `Simultaneous extraction`, or `Recovery`, and expects regional/aquifer/quota features (`aquifer_type`, `nearby_well_average_depth_m`, `authorized_volume_litres`) that do not exist on the physical rig.
4. **Model B Synthetic Flow-Meter Shortcut:** `has_actual_volume` correlates strongly with `SUSPICIOUS_UNVERIFIED` in synthetic data (`32.8%` vs `73.3%`), which would mislead behavior if ported naively.
5. **Model D Circular Evaluation Reference (`reference_status`):** Reuses `local_vs_peer_excess_m >= 1.10` and sufficiency rules in ground-truth construction (already documented in `reports/model_evaluation_audit.md`; unaffected for historical Telangana trend use).

---

## 11. Recommended Implementation Sequence & Single Most Important Next Task

1. **Step 1 (Highest Priority — Single Most Important Next Task):** Build and calibrate the **Hardware Telemetry Ingestion + Physics-Based Water-Balance Estimator ($Q_{\text{hidden}} = Q_{\text{in}} - Q_{\text{registered}} - A \frac{dh}{dt}$)** for the ESP32 + HC-SR04 + ZJ-S201 + INA219 rig (including sensor health checks, smoothing, uncertainty bounds $\sigma_{Q_{\text{hidden}}}$, and structured CSV logging of labelled physical runs).
2. **Step 2:** Collect calibrated real hardware runs across all 5 physical scenarios (`Normal resting`, `Registered extraction`, `Unmonitored extraction`, `Simultaneous extraction`, `Recovery`) plus deliberate sensor-fault injections.
3. **Step 3:** Train a dedicated **Hardware Anomaly & 5-State Scenario Classifier** using short-window physical features (`h`, `dh/dt`, `Q_registered`, `Q_hidden`, `I_INA219`, `V_INA219`, `P_pump`, rolling stats) with leave-trial-out validation—keeping synthetic Models A–C archived as simulation prototypes and Model D + the Telangana monthly analyzer isolated as historical regional modules.
4. **Step 4:** Build the backend API and live visualization/dashboard consuming the validated physics residuals and hardware ML predictions.

> **Single Most Important Next Implementation Task:** **Implement the Hardware Telemetry Ingestion & Calibrated Physics-Based Water-Balance Estimator ($Q_{\text{hidden}}$)**—it directly fuses HC-SR04 level, ZJ-S201 registered flow, container cross-sectional area $A$, and INA219 electrical state to detect unmonitored extraction on the physical rig immediately without relying on incompatible synthetic borewell/aquifer features, while simultaneously generating clean labelled trial data for hardware ML models.
