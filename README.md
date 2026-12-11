# AQUATRACE — Synthetic Groundwater Monitoring, Behavioral Fingerprinting & ML Benchmark

> **PROVENANCE & SCIENTIFIC DISCLAIMER:** Every record, borewell coordinate, time series, event, and model evaluation in **AQUATRACE** is **100% SYNTHETIC** (`data_source = SYNTHETIC`). No record represents real-world measured groundwater data. Model performance on these synthetic scenarios reflects consistency with the underlying simulation and **does not** establish real-world illegal groundwater extraction detection capability.

---

## 1. Project Objective

AQUATRACE is an end-to-end synthetic data generation and machine learning pipeline designed for monitoring registered borewells across hypothetical regions of Telangana, India. It addresses four core analytical tasks:

1. **Per-Well Behavioral Fingerprinting & Anomaly Detection (Task A):** Learn each borewell's independent operating signature from normal behaviour and detect localized deviations without relying on one global threshold.
2. **Regional vs. Localized Context Disambiguation (Task B):** Distinguish broad seasonal or regional groundwater decline (shared across nearby peer wells) from isolated local extraction anomalies, with cautious abstention (`INSUFFICIENT_EVIDENCE`) when peer coverage or sensor health is inadequate.
3. **Post-Pumping Water-Level Recovery Prediction (Task C):** Predict 90% drawdown recovery time and post-shutdown water-level depths at `+15`, `+30`, `+60`, and `+120` minute horizons for well-observed pumping events.
4. **Multi-Class Event Diagnostics (Task D):** Classify 8 synthetic pumping, regional, and telemetry-fault scenarios under strict anti-leakage evaluation.

---

## 2. Repository Structure

```text
aquatrace_final/
├── data/
│   ├── raw/
│   │   └── well_monitoring.csv              # Dataset 1: 1,914,128 raw sensor & telemetry rows
│   ├── processed/
│   │   ├── well_fingerprint.csv             # Dataset 2: 18,250 daily per-well behavioral features
│   │   └── seasonal_groundwater.csv         # Dataset 3: 18,250 daily regional & seasonal context rows
│   ├── events/
│   │   └── extraction_recovery_events.csv   # Dataset 4: 1,600 labelled extraction & recovery events
│   └── metadata/
│       ├── wells.csv                        # 50 independent synthetic borewells across 5 Telangana regions
│       └── dataset_dictionary.csv           # 80-row machine-readable column dictionary
├── models/
│   ├── anomaly_model.pkl                    # Task A: IsolationForest + per-well baseline bundle
│   ├── seasonal_model.pkl                   # Task B: HGB cautious regional/local classifier
│   ├── recovery_model.pkl                   # Task C: HGB recovery time & multi-horizon depth models
│   └── event_classifier.pkl                 # Task D: HGB 8-class synthetic event classifier
├── src/
│   ├── config.py                            # Central simulation, split, and anti-leakage constants
│   ├── simulation/
│   │   ├── groundwater_dynamics.py          # Borewell population, climate/lagged recharge, well physics
│   │   ├── scenario_generator.py            # Labelled scenario & routine baseline session planner
│   │   └── generate_dataset.py              # Reproducible dataset & dictionary generator (--seed)
│   ├── processing/
│   │   ├── fingerprint_features.py          # Derives Dataset 2 strictly from Dataset 1
│   │   ├── seasonal_features.py             # Derives Dataset 3 causally from Datasets 1 & 2
│   │   └── event_extraction.py              # Derives Dataset 4 physical metrics from Dataset 1
│   ├── training/
│   │   ├── train_anomaly.py                 # Task A training & chronological/LWO evaluation
│   │   ├── train_seasonal.py                # Task B training & cautious abstention evaluation
│   │   ├── train_recovery.py                # Task C recovery time & horizon depth training
│   │   └── train_event_classifier.py        # Task D 8-class training & evaluation
│   └── evaluation/
│       ├── leakage_checks.py                # Programmatic feature & split anti-leakage assertions
│       ├── data_validation.py               # 16 automated data integrity & physics checks
│       ├── evaluate_models.py               # Trains all 4 models, writes report, builds plots
│       └── visualizations.py                # Generates all 9 diagnostic & evaluation charts
├── reports/
│   ├── dataset_summary.md                   # Population, aquifer, and scenario distribution summary
│   ├── data_quality_report.md               # Automated validation & missingness audit
│   ├── model_evaluation.md                  # Chronological & Leave-Wells-Out benchmark metrics
│   └── visualizations/                      # 9 PNG plots (01 through 09)
├── requirements.txt
└── README.md
```

---

## 3. Sampling Strategy & Dataset Specifications

### Sampling Strategy (`well_monitoring.csv`)
To balance 12-month continuous coverage with high-resolution pumping/recovery dynamics and manageable file size:
- **15-minute baseline grid:** Every borewell is sampled every 15 minutes across the full 365-day year (`2025-01-01T00:00:00+05:30` to `2025-12-31T23:45:00+05:30`).
- **5-minute event monitoring cadence:** Added around all 1,600 labelled scenarios (and ~6% of routine baseline sessions) from `event_start - 15 min` through `event_end + 180 min`.
- **1-minute high-frequency bursts:** Added on ~24% of labelled events across `event_start - 10 min` through `event_end + 90 min` to resolve steep initial drawdown and fast wellbore-storage recovery.
- Total rows across all 50 wells: **1,914,128** unique `(well_id, timestamp)` records.

### Dataset Overview & Column Reference

The full machine-readable schema is also exported in [dataset_dictionary.csv](data/metadata/dataset_dictionary.csv).

#### A. Well Population Metadata — `data/metadata/wells.csv` (50 rows)
| Column | Type | Unit | Origin | Definition |
|---|---|---|---|---|
| `well_id` | string | identifier | metadata | Unique synthetic well ID (`AQW-001` to `AQW-050`) |
| `region_id` | string | categorical | metadata | 5 synthetic Telangana regions (`TG_REG_NORTH`, `TG_REG_CENTRAL`, `TG_REG_SOUTH`, `TG_REG_EAST`, `TG_REG_WEST`) |
| `latitude`, `longitude` | float | degrees | metadata | Synthetic approximate coordinates in Telangana |
| `coordinate_type` | string | categorical | metadata | Always `SYNTHETIC_APPROXIMATE` |
| `baseline_resting_water_depth_m` | float | m | metadata | Well-specific baseline depth to water below reference point |
| `aquifer_type` | string | categorical | metadata | Synthetic category (`FRACTURED_GRANITE_SYNTH`, `GNEISSIC_HARDROCK_SYNTH`, `WEATHERED_BASALT_SYNTH`, `ALLUVIAL_SAND_SYNTH`, `SEDIMENTARY_SHALE_SYNTH`) |
| `well_depth_m` | float | m | metadata | Total drilled depth (41.9 m – 97.5 m) |
| `normal_drawdown_range_m` | string | m | metadata | Expected normal drawdown range (`min-max`) |
| `normal_drawdown_min_m`, `normal_drawdown_max_m` | float | m | metadata | Numeric bounds of normal drawdown |
| `typical_recovery_rate_m_per_hour` | float | m/h | metadata | Characteristic post-shutdown recovery speed |
| `normal_pump_duration_min` | integer | min | metadata | Typical single pumping session duration |
| `typical_daily_pumping_sessions` | float | count/day | metadata | Expected daily routine pumping frequency |
| `authorized_daily_extraction_limit_litres` | float | L | metadata | Registered daily extraction quota |
| `installation_date` | ISO date | YYYY-MM-DD | metadata | Synthetic telemetry commissioning date |
| `sensor_sampling_interval_min` | integer | min | metadata | Baseline interval (`15` min) |
| `nominal_pump_current_a` | float | A | metadata | Expected motor load current when pumping |
| `nominal_flow_rate_lpm` | float | L/min | metadata | Internal hydraulic discharge rate |
| `has_flow_meter` | boolean | bool | metadata | Whether an inline flow meter is installed (39/50 wells) |
| `recharge_lag_days` | integer | days | metadata | Characteristic rainfall-to-aquifer infiltration lag |
| `data_source` | string | constant | metadata | Always `SYNTHETIC` |

#### B. Dataset 1: Raw Well Monitoring — `data/raw/well_monitoring.csv` (1,914,128 rows)
| Column | Type | Unit | Origin | Definition |
|---|---|---|---|---|
| `timestamp` | ISO 8601 | `+05:30` | raw_sensor_reading | Observation timestamp in IST |
| `well_id` | string | identifier | raw_sensor_reading | Foreign key to `wells.csv` |
| `region_id` | string | categorical | metadata | Borewell region ID |
| `water_level_depth_m` | float | m | raw_sensor_reading | Depth below measuring reference point (larger = deeper); null when `MISSING_READING` |
| `pump_status` | string | `ON`/`OFF` | raw_sensor_reading | Reported pump relay status |
| `pump_current_a` | float | A | raw_sensor_reading | Measured motor current |
| `rainfall_mm` | float | mm | raw_sensor_reading | Interval rainfall accumulation |
| `sensor_status` | string | categorical | raw_sensor_reading | `OK`, `MISSING_READING`, `DRIFT_SUSPECTED`, or `OUTLIER_SPIKE` |
| `scenario_id` | string | identifier | simulation_label | `BASELINE_NORMAL` or `SCN_2025_XXXX` (never used as ML input) |
| `data_source` | string | constant | metadata | Always `SYNTHETIC` |

#### C. Dataset 2: Well Behavioral Fingerprint — `data/processed/well_fingerprint.csv` (18,250 rows)
All features are **calculated strictly from Dataset 1** (unavailable metrics remain null):
- `well_id`, `observation_date` (`YYYY-MM-DD`)
- `resting_water_level_m` (m): median of valid settled pump-OFF readings
- `resting_level_variability_m` (m): standard deviation of settled pump-OFF readings
- `drawdown_m` (m), `maximum_drawdown_m` (m): mean and max session drawdown (`max_depth - pre_pumping_resting_level`)
- `drawdown_rate_m_per_hour` (m/h): drawdown divided by elapsed pumping hours
- `recovery_rate_m_per_hour` (m/h): post-shutdown depth decrease divided by elapsed recovery hours
- `recovery_time_min` (min): minutes after shutdown to recover **90%** of drawdown (`RECOVERY_THRESHOLD_FRACTION = 0.90`); null if censored/rest day
- `pump_duration_min` (min): integrated ON time from `pump_status` transitions
- `pumping_sessions_per_day` (count/day): distinct `OFF -> ON` transitions
- `average_pump_current_a` (A): mean current during pump-ON samples
- `water_level_variability_m` (m): daily standard deviation of valid water-level readings
- `fingerprint_deviation_score` (dimensionless z-RMS): deviation from **that individual well's** training-period normal baseline
- `feature_quality_flag`: `VALID`, `NO_PUMPING_REST_DAY`, `PARTIAL_RECOVERY`, or `SENSOR_DEGRADED`
- `scenario_id`, `data_source` (`SYNTHETIC`)

#### D. Dataset 3: Seasonal & Regional Context — `data/processed/seasonal_groundwater.csv` (18,250 rows)
- `date`, `region_id`, `well_id`
- `daily_rainfall_mm` (mm), `monthly_rainfall_mm` (mm, causal month-to-date), `cumulative_30_day_rainfall_mm` (mm, causal trailing 30-day sum)
- `seasonal_period`: `WINTER` (Jan–Feb), `PRE_MONSOON` (Mar–May), `SOUTHWEST_MONSOON` (Jun–Sep), `POST_MONSOON` (Oct–Dec)
- `regional_groundwater_trend_m` (m): causal 7-day rolling regional median resting anomaly relative to well baselines
- `nearby_well_average_depth_m` (m): leave-one-out mean resting depth of peer wells in the same region
- `nearby_well_count` (count): number of valid peer wells
- `regional_decline_indicator`: `NORMAL`, `WATCH_REGIONAL_DECLINE`, or `REGIONAL_DECLINE`
- `data_source` (`SYNTHETIC`)

#### E. Dataset 4: Extraction & Recovery Events — `data/events/extraction_recovery_events.csv` (1,600 rows)
- `event_id`, `scenario_id`, `well_id`, `region_id`, `event_start_time`, `event_end_time`, `pump_duration_min` (min)
- `authorized_volume_litres` (L), `actual_volume_litres` (L — populated only when simulated flow meter exists; 545/1,600 events are null)
- `extraction_authorization_status` (`AUTHORIZED` / `UNVERIFIED` — excluded from ML inputs to avoid target leakage)
- `event_label` (8 synthetic classes; illustrative distribution: 40% `NORMAL_AUTHORIZED`, 12% `EXCESS_AUTHORIZED`, 12% `SUSPICIOUS_UNVERIFIED`, 12% `REGIONAL_SEASONAL_DECLINE`, 8% `RAPID_DRAWDOWN`, 8% `SLOW_RECOVERY`, 4% `SENSOR_FAULT`, 4% `PUMP_STATUS_MISMATCH`)
- `pre_pumping_resting_level_m` (m), `maximum_drawdown_m` (m), `drawdown_rate_m_per_hour` (m/h), `recovery_rate_m_per_hour` (m/h), `recovery_time_min` (min), `recovery_threshold_fraction` (`0.90`)
- `event_quality`: `COMPLETE` (1,391), `PARTIAL_RECOVERY_CENSORED` (122), `DEGRADED_SENSOR` (64), `NO_DRAWDOWN_DETECTED` (23)
- `data_source` (`SYNTHETIC`)

---

## 4. Hydrogeological Assumptions & Limitations

1. **Independent Borewells (No Inter-Well Hydraulics):** Each borewell is modelled as an independent groundwater point source. No pipes, tanks, or connected chambers link wells. Peer correlation arises solely from shared regional rainfall climatology, seasonal evapotranspiration curves, and regional stress windows.
2. **Lagged Rainfall Recharge:** Infiltration is convolved with an asymmetric gamma impulse kernel (zero day-0 jump, peak lag 10–35 days depending on synthetic aquifer category).
3. **Short-Term Recovery vs. Aquifer Recharge:** Post-pumping water-level recovery reflects local hydraulic head equilibration around the borehole, **not** long-term aquifer recharge.
4. **Illustrative Scenario Prevalence:** The 8-class event mix (`40% / 12% / 12% / 12% / 8% / 8% / 4% / 4%`) is an illustrative benchmark distribution with deliberate class overlap (`SUSPICIOUS_UNVERIFIED` vs. `EXCESS_AUTHORIZED` vs. `REGIONAL_SEASONAL_DECLINE`), not real-world prevalence.
5. **Authorization Caution:** `SUSPICIOUS_UNVERIFIED` represents unverified/unscheduled extraction telemetry and is explicitly not labelled or proven to be illegal extraction.

---

## 5. Reproducibility, Validation & Model Training

### Regenerate All Datasets (Fixed Random Seed)
```bash
pip install -r requirements.txt
python -m src.simulation.generate_dataset --seed 42 --n-events 1600
```

### Run Automated Data Validation & Anti-Leakage Audits
```bash
python -m src.evaluation.data_validation
```
All **16 automated validation checks** (primary keys, foreign keys, ISO timestamps, physical well-bottom bounds, pump current consistency, 0.0010 m max drawdown agreement with raw time series, flow-meter volume rules, and 7 ML anti-leakage checks) passed and are documented in [data_quality_report.md](reports/data_quality_report.md).

### Train Individual Models or Run Full Evaluation + Visualizations
```bash
python -m src.training.train_anomaly
python -m src.training.train_seasonal
python -m src.training.train_recovery
python -m src.training.train_event_classifier

# Or run all four models, write reports/model_evaluation.md, and generate all 9 charts:
python -m src.evaluation.evaluate_models
```

---

## 6. Summary of Evaluation Results (Held-Out Sets)

Full metrics, baselines, and per-class tables are in [model_evaluation.md](reports/model_evaluation.md) and plotted in `reports/visualizations/`.

- **Task A (Per-Well Anomaly Detection):** `IsolationForest` achieved **ROC-AUC = 0.9046 / F1 = 0.6316** on chronological held-out months (vs. Z-score baseline `0.7926 / 0.3168`) and **ROC-AUC = 0.9001 / F1 = 0.6568** on 10 unseen Leave-Wells-Out borewells. Single-well anomaly detection triggered a **24.53% false-alarm rate** on `REGIONAL_SEASONAL_DECLINE` days, motivating Task B.
- **Task B (Regional vs. Localized Context):** `HistGradientBoosting` with cautious abstention (`INSUFFICIENT_EVIDENCE`) achieved **Accuracy = 0.9616 / Macro-F1 = 0.6298** chronologically (vs. LogisticRegression baseline `0.8354 / 0.3556`) and **0.9792 / 0.7957** on unseen wells.
- **Task C (Recovery Prediction on 1,391 COMPLETE Events):** `HistGradientBoostingRegressor` predicted 90% recovery time with **MAE = 28.52 min / RMSE = 41.31 min** chronologically (vs. Dummy median `68.72 / 85.42 min`, Ridge `30.17 / 41.37 min`) and **MAE = 33.46 min** on unseen wells; post-shutdown depth horizons (`+15` to `+120 min`) achieved **MAE = 0.31–0.34 m**.
- **Task D (8-Class Event Classification):** `HistGradientBoosting` achieved **Accuracy = 0.8552 / Macro-F1 = 0.8621** chronologically (vs. LogisticRegression `0.7448 / 0.7455`, Dummy `0.3586 / 0.0660`) and **0.9156 / 0.9104** on unseen wells. Ambiguous classes (`SUSPICIOUS_UNVERIFIED` F1 = `0.5333`, `REGIONAL_SEASONAL_DECLINE` F1 = `0.7097`) reflect realistic overlap without target leakage.

---

## 7. Transitioning to Real Device Telemetry

When real IoT borewell telemetry replaces synthetic data:
1. **Ingest Adapter:** Map real pressure-transducer depth, CT-clamp current, relay status, rain-gauge, and flow-meter streams into the exact `well_monitoring.csv` schema (`data_source = "FIELD_TELEMETRY"`), retaining `sensor_status` quality flags.
2. **Well Commissioning Calibration:** Populate `wells.csv` from hydrogeological logs and an initial verified normal baseline period for each physical borewell rather than synthetic priors.
3. **Re-baseline & Retrain:** Recompute `well_fingerprint.csv`, `seasonal_groundwater.csv`, and `extraction_recovery_events.csv` using the unchanged `src/processing/` modules, then retrain all models on verified field-labelled episodes while keeping chronological and unseen-well validation guards active.
