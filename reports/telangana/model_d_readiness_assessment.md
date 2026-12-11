# AQUATRACE — Model D Readiness Assessment for Real Telangana Data

> **Scope:** Inspection of existing Model D (`src/training/train_seasonal.py`, `src/evaluation/evaluate_seasonal.py`, `models/seasonal_model.pkl`) against the verified quality of the real Telangana datasets. No models were trained or modified.

## 1. Existing Model D Implementation Specifications

- **Primary Class:** `SeasonalRegionalAnalyzer` (`models/seasonal_model.pkl`, `src/training/train_seasonal.py`).
- **Expected Input Columns for `SeasonalRegionalAnalyzer.predict(df)`:**
  - `window_valid_obs` (valid daily readings in trailing 21-day window)
  - `nearby_well_count` (count of valid peer wells in same region)
  - `local_anomaly_m` (`resting_water_level_m - baseline_resting_water_depth_m`)
  - `peer_anomaly_m` (`nearby_well_average_depth_m - peer_baseline_avg_m`)
  - `local_vs_peer_excess_m` (`local_anomaly_m - peer_anomaly_m`)
  - `well_theil_sen_slope`, `well_mk_p_value` (21-day trailing `safe_theil_sen_slope` and `mann_kendall_test`)
  - `peer_theil_sen_slope`, `peer_mk_p_value` (21-day trailing peer slope and Mann-Kendall p-value)
  - `regional_groundwater_trend_m` (7-day rolling regional median anomaly)
  - `cumulative_30_day_rainfall_mm` (trailing 30-day rainfall sum)
- **Comparison GBDT Features (`GB_COMPARE_*`):** `['local_anomaly_m', 'peer_anomaly_m', 'local_vs_peer_excess_m', 'well_theil_sen_slope', 'well_mk_z', 'peer_theil_sen_slope', 'peer_mk_z', 'regional_groundwater_trend_m', 'nearby_well_count', 'daily_rainfall_mm', 'rolling_7_day_rainfall_mm', 'cumulative_30_day_rainfall_mm', 'monthly_rainfall_mm', 'seasonal_period']`.
- **Outputs:** `['LOCALIZED_ANOMALY', 'POSSIBLE_REGIONAL_DECLINE', 'NO_SIGNIFICANT_REGIONAL_DECLINE', 'INSUFFICIENT_EVIDENCE']`.
- **Minimum Observation & Sufficiency Rules:** Requires `window_valid_obs >= 10` (within a **21-day daily window**) AND `nearby_well_count >= 4` AND non-null `local_anomaly_m` and `peer_anomaly_m`; otherwise outputs `INSUFFICIENT_EVIDENCE`.
- **Rainfall Dependency:** Compares `cumulative_30_day_rainfall_mm` against `dry_30d_rainfall_mm` (`1.6 * dry_30d_rainfall_mm` gating significant peer trend classification).

## 2. Critical Compatibility Gaps with Real Telangana Data

1. **Temporal Cadence Mismatch (21-Day Daily Window vs. ~31-Day Monthly Manual Readings):**
   - Existing `build_seasonal_analysis_frame(window_days=21)` assumes **daily** observations. On `telangana_manual_clean.csv` (`~31-day` median spacing), a 21-day window contains `0` or `1` observation (`window_valid_obs <= 1 < 10`), causing Model D to classify **100% of manual rows as `INSUFFICIENT_EVIDENCE`** unless adapted to a multi-month/seasonal window (e.g., 12–24 monthly observations).
2. **Absence of Documented Rainfall Data:**
   - Neither Telangana groundwater CSV contains rainfall (`daily_rainfall_mm` / `cumulative_30_day_rainfall_mm`). **Do not** substitute synthetic rainfall or fabricated district averages; Model D's rainfall gating must either be disabled (`None`/optional) or backed by an external, documented IMD/Telangana district rainfall dataset.
3. **Unverified Sign Conventions & Zero-Reading Inflation Prevent Naive Median Normalization:**
   - In `telangana_manual_clean.csv`, normalizing each station against its own median is unsafe when `47.05%` of values are `0.0` (including `6` all-zero stations and `568` stations with `> 10 m` jumps to/from `0.0`) because `median` itself shifts to `0.0` on stations with `> 50%` zeros.
   - In `telangana_telemetry_clean.csv`, stations use conflicting signs (`8` negative-only, `6` positive-only, `1` mixed `TSGWD_1155`) and only cover ~90 days in late 2020 across `10` districts (`1–3` stations per district, failing `nearby_well_count >= 4`!).
4. **Synthetic Threshold Calibration:**
   - Existing thresholds (`local_excess_threshold_m = 1.10 m`, `regional_anomaly_threshold_m = 1.25 m`, `dry_30d_rainfall_mm`) were calibrated on synthetic positive depths (`water_level_depth_m` where larger = deeper). Applying positive-depth thresholds to negative-sign stations reverses the physical meaning of decline!

## 3. Which Real Telangana Stations Can Be Used Without Unsupported Assumptions

- **Immediately Usable (Strict Subset — `133` Manual Stations):** The `133` manual stations categorized as **`Suitable for analysis`** (`0%` exact zeros, `0` negative readings, `136–153` monthly observations across `2007–2020`, consistent positive scale) can support monthly/seasonal and yearly Theil-Sen / Mann-Kendall trend evaluation **without** normalizing away zeros or guessing signs.
- **Conditionally Usable After Telangana GWD Confirmation (`882` Manual Stations):** The `882` manual stations with partial exact-`0.0` runs (especially `2017–2020` where zeros drop to `0%–9.7%`) can be evaluated once GWD confirms whether `0.0` encodes missing/dry readings.
- **Currently Blocked (`9` Manual + All `16` Telemetry Stations for Model D):** `9` manual stations (`6` all-zero, `3` negative) and all `16` telemetry stations (`5` `<24` obs, `8` negative/mixed/zero unverified convention, and `3` positive-only covering only ~3 months with `<4` district peers) cannot be used for Model D regional peer analysis without unsupported assumptions.