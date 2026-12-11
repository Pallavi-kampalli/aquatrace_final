# AQUATRACE — Physics Engine Defect Correction & Hardening Report

**Report Date:** 2026-12-11  
**Audit Reference:** `reports/physics_engine_audit.md`  
**Modified Modules:** `src/physics/{__init__.py, calibration.py, filtering.py, sensor_quality.py, water_balance.py}`  
**New Regression Suite:** `tests/test_physics_regression.py` (`17` test functions covering all `20` required scenarios)  
**Unmodified Guarantees:** Existing Models A–D, `.pkl`/`.json` artifacts, synthetic datasets, real Telangana datasets, and the Telangana monthly trend analyzer were left untouched.

---

## 1. Summary of Defects Fixed

| ID | Defect (from Audit) | Root Cause Before Fix | Correction Implemented | Verification |
|---|---|---|---|---|
| **A** | Temporal misalignment during pump transitions (`water_balance.py`) | `evaluate_water_balance_series` paired window OLS `dh/dt` against scalar `registered_flow_lpm`, `refill_flow_lpm`, and INA219 from terminal row `idx` only, and `estimate_water_balance` accepted scalars only. | Added sequence support in `estimate_water_balance`; integrated flow series `Q(t)` into cumulative flow volume `U(t)` over identical valid timestamps and applied the same OLS slope operator as storage $V(t)$; added refill-state `TRANSITION` detection across windows returning `INSUFFICIENT_EVIDENCE`; enforced `min_window_flow_coverage` without substituting `NaN` with zero. | `test_01`, `test_02`, `test_03`, `test_06`, `test_07`, `test_17_and_18` (`test_physics_regression.py`) |
| **B** | Boundary spike leakage in sliding windows (`filtering.py`, `water_balance.py`) | `evaluate_water_balance_series` sliced `win` before calling `filter_water_level_series`, leaving `rolling_med` uninitialized (`NaN`) at indices `0..1` so previously rejected spikes re-entered OLS. | `evaluate_water_balance_series` now executes strictly causal `filter_water_level_series` once across the full continuous series before window slicing so outliers stay `NaN` permanently across overlapping windows. | `test_08_single_spike_sliding_through_windows_never_reenters_ols` |
| **C** | Frozen ultrasonic detection unreachable in series mode (`sensor_quality.py`, `water_balance.py`) | Default `window_size=5` was shorter than `frozen_min_samples=10`, making `_check_frozen_readings` dead code; `NaN` gaps did not reset runs. | Added continuous `detect_frozen_runs()` resetting on missing/NaN values and level changes `> frozen_tolerance_cm`, enforcing both sample count and `frozen_min_duration_s`, wired into `evaluate_water_balance_series`. | `test_09_and_10_frozen_readings_across_series_and_recovery_after_change` |
| **D** | Equipment anomaly vs. sensor fault & mismatch debounce (`sensor_quality.py`, `water_balance.py`) | Pump-flow mismatches collapsed into generic `INSUFFICIENT_EVIDENCE`; no debounce; mid-transition ON/OFF pairs risked false mismatch. | Added `DetectionStatus.EQUIPMENT_ANOMALY` and `PumpState.TRANSITION`; performs point-wise aligned pump-state vs. flow checks and requires `mismatch_persistence_windows` consecutive sufficient windows before raising `EQUIPMENT_ANOMALY`. | `test_12_equipment_anomalies_and_debounce` |
| **E** | Unscaled step-jump fault across long gaps (`sensor_quality.py`, `filtering.py`) | Fixed `abs(dh) > 25.0 cm` triggered `SENSOR_FAULT` across multi-minute gaps with plausible drain rate; no max gap option or gap baseline reset. | Replaced unscaled default jump cap with time-aware `allowed = R_max * dt + max(step_noise_allowance_cm, 3.5*sqrt(2)*sigma_h)`; added `max_rate_sample_gap_s` to `LevelFilterConfig` and gap-induced causal baseline reset. | `test_11_long_telemetry_gaps_time_aware_plausibility` |
| **F** | Variable container area evaluated at endpoint (`calibration.py`, `water_balance.py`) | `area_lookup_cm2` evaluated `A(h_latest)` only at window end instead of integrating container geometry. | Added `volume_at_height_litres` ($V(h)=\frac{1}{1000}\int_0^h A(u)\,du$ via composite 5-point Gauss-Legendre quadrature or optional `volume_lookup_litres`) and computes variable storage rate directly via OLS $dV/dt \times 60$. | `test_14_variable_container_geometry_integrated_volume` |
| **G** | Missing hysteresis & noisy production defaults (`water_balance.py`) | No lower release threshold or release persistence; `consecutive` reset immediately below `enter_threshold`. | Implemented full enter/hold/release hysteresis (`release_threshold_lpm` / `release_threshold_fraction`, `release_persistence_windows`) and added `WaterBalanceConfig.recommended_production()` explicitly marked as uncalibrated defaults. | `test_16_hysteresis_and_recommended_production_config` |
| **H** | Stale geometry fault poisoning follow-up windows (`sensor_quality.py`) | Single out-of-range distance kept `geometry_bad > 0` (`SUSPECT`) for `W - 1` healthy follow-up windows even after being dropped to `NaN`. | Only current-sample invalid readings or `>= max_invalid_level_fraction` trigger `INVALID`; isolated historical out-of-range samples log `HISTORICAL_BAD_LEVEL_SKIPPED` without degrading healthy windows. | `test_13_sensor_fault_and_no_stale_geometry_contamination` |
| **I** | Spike self-masking in `outlier_method="zscore"` (`filtering.py`) | Including sample `i` inside its own rolling window inflated `std` and allowed extreme spikes to mask themselves. | Causal sequential filtering compares sample `i` exclusively against strictly past accepted baseline observations (`< i`) with consecutive-same-sign shift recovery. | `test_20_causal_zscore_rejects_extreme_spike_without_baseline_inflation` |

---

## 2. Before-and-After Numerical Verification Examples

1. **Normal Pump Shutdown (`test_01_normal_pump_shutdown_repro_fixed`):**
   - Scenario: Pump extracting `6.0 L/min` (`d = 30.00 -> 31.00 cm` at `5s` steps) shuts down cleanly to `0.0 L/min` at `idx = 5` (`d = 31.00 cm`).
   - **Before:** Pairwise OLS `S = -4.8 L/min` paired against scalar terminal `Q_reg(5) = 0.0` yielded **`+4.80 L/min` -> `POSSIBLE_UNEXPLAINED_LOSS`**.
   - **After:** Point-wise pump state evaluates `PumpState.TRANSITION` and cumulative interval flow yields $\bar{Q}_{\text{reg}} = 4.80\text{ L/min}$ matching $S = -4.80\text{ L/min}$ -> **`estimated_unexplained_flow_lpm = 0.000000 L/min`, `detection_status = NORMAL`**.
2. **Sliding `-8.75 cm` Ultrasonic Spike (`test_08_single_spike_sliding_through_windows_never_reenters_ols`):**
   - Scenario: Steady `6.0 L/min` registered flow (`d = 30.0 + 0.05*t`) with single glitch `d[4] = 22.0 cm` (`-8.75 cm` distance spike).
   - **Before:** Spike rejected at `idx = 4..6`, then missed at window boundary indices `idx = 7, 8`, yielding **`+21.6 L/min` and `+43.2 L/min` -> `POSSIBLE_UNEXPLAINED_LOSS`**.
   - **After:** Continuous causal filter masks `idx = 4` as `is_outlier=True` (`NaN`) permanently -> **`0.000000 L/min` (`NORMAL`) across every window `idx = 4..8`**.
3. **12-Sample Frozen Ultrasonic Sequence (`test_09_and_10`):**
   - **Before:** Under `evaluate_water_balance_series(..., window_size=5)`, returned `VALID / NORMAL` at `idx = 11`.
   - **After:** `detect_frozen_runs` catches frozen state independently of `window_size`, returning **`INVALID / SENSOR_FAULT`** from `idx = 9..11`, and resets cleanly to `VALID / NORMAL` when movement resumes.
4. **Conical Variable-Area Tank (`test_14_variable_container_geometry_integrated_volume`):**
   - Geometry: $A(h) = \pi(10 + 0.5 h)^2\;\text{cm}^2$, true drain $12.0\text{ L/min}$ from $h=70\text{ cm}$.
   - Exact $V(h)$ Gauss-Legendre integration + OLS $dV/dt$ recovers `storage_change_rate_lpm = -12.000000 L/min` and `estimated_unexplained_flow_lpm = 0.000000 L/min` (`tol < 1e-6`).

---

## 3. Changes to Public Interfaces

- **Backward-Compatible Extensions:**
  - `ContainerGeometry`: added optional `volume_lookup_litres`, `is_variable_area`, and `volume_at_height_litres()`.
  - `LevelFilterConfig`: added optional `max_rate_sample_gap_s`; **`centered_window=True` now raises `ValueError`** to enforce strict causal live safety.
  - `filtering`: exported `estimate_ols_slope_window()`; `sensor_quality`: added `PumpState.TRANSITION`, `RefillState.TRANSITION`, `DetectionStatus.EQUIPMENT_ANOMALY`, `detect_frozen_runs()`, and `frozen_min_duration_s` / `step_noise_allowance_cm` / `min_window_flow_coverage` on `SensorQualityConfig`. Notice `SensorQualityConfig.max_single_step_jump_cm` now defaults to `None` (superseded by time-aware rate bounds).
  - `WaterBalanceConfig`: added hysteresis & mismatch debounce fields plus `WaterBalanceConfig.recommended_production()`.
  - `estimate_water_balance()`: now accepts both scalar and sequence inputs for flow, refill, and INA219 telemetry, plus optional hysteresis state arguments (`prior_below_release`, `alert_currently_active`, `prior_mismatches`).
  - `WaterBalanceResult` & `evaluate_water_balance_series()`: appended `consecutive_below_release`, `alert_active`, and `consecutive_mismatches`.

---

## 4. Test Coverage & Exact Execution Results

- **Physics Unit & Regression Hardening Suite (Updated after final blocking fixes):**  
  `python -m pytest tests/test_flow_calibration.py tests/test_water_level_filtering.py tests/test_sensor_quality.py tests/test_water_balance.py tests/test_physics_regression.py -v`  
  **Result:** **`43 passed, 0 failed`** (`1` `PytestRemovedIn10Warning`) in `2.30s`.
- **Full Project Regression Suite (Updated after final blocking fixes):**  
  `python -m pytest -v`  
  **Result:** **`67 passed, 0 failed`** (`6,399` warnings: `1` `PytestRemovedIn10Warning` from `anyio`, `6,398` NumPy 2.5 `joblib` unpickling `DeprecationWarning`s, `0` errors) in `110.70s` (`0:01:50`).  
  *(See `reports/physics_engine_final_corrections.md` for post-correction audit Defect 1 & Defect 2 closure details.)*

---

## 5. Remaining Calibration Requirements & Limitations

- **Empirical Benchtop Calibration Pending:** `sensor_reference_height_cm`, `cross_sectional_area_cm2` / `area_lookup_cm2`, HC-SR04 `min/max_valid_distance_cm` and noise floor `mad_floor_cm`, ZJ-S201 `pulses_per_litre` and `zero_flow_deadband_hz`, INA219 idle/running thresholds, and $1\sigma$ uncertainties in `UncertaintyConfig` must be measured empirically on the physical container before hardware deployment.
- **Limitations:** Thresholds currently use uncalibrated placeholder defaults; acoustic speed-of-sound temperature compensation and free-surface wave suppression beyond causal MAD/median filtering are not yet included; results detect hydraulic balance discrepancies and equipment mismatches cleanly without claiming proven illegal extraction.
