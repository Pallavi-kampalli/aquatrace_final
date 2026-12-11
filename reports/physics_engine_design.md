# AQUATRACE — Physics-Based Unexplained Water-Loss Estimator Design & Test Report

**Module Package:** `src/physics/` (`calibration.py`, `filtering.py`, `sensor_quality.py`, `water_balance.py`)  
**Target Hardware Prototype (Future Integration):** ESP32 + HC-SR04 ultrasonic sensor + ZJ-S201 flow sensor + INA219 current/voltage sensor + 12V DC pump + single water container (registered pump outlet, separate unmonitored manual outlet, controlled refill source).  
**Scope & Isolation:** Hardware-independent mathematical estimation layer hardened against all audit findings. Zero ESP32 firmware, backend APIs, dashboards, synthetic training generators, ML model changes, or Telangana dataset merges are included. Physical calibration has **not** yet been executed on live hardware.

---

## 1. Governing Mathematical Equations

### 1.1 Water Height Conversion & Integrated Container Volume (HC-SR04)
HC-SR04 measures downward air-gap distance $d_{\text{measured}}$ from transducer face to water surface:
$$h_{\text{cm}} = H_{\text{sensor,cm}} - d_{\text{measured,cm}}, \qquad h_{\text{m}} = \frac{h_{\text{cm}}}{100}$$
- Water height $h$ increases **upward** from the container floor ($h = 0$).
- Readings outside $[d_{\min}, d_{\max}]$ or yielding $h < 0$ or $h > H_{\text{sensor}}$ are rejected without silent substitution.
- **Volume-Height Relationship:**
  $$V(h) = \frac{1}{1000}\int_0^{h} A(u)\,du\quad(\text{Litres})$$
  Constant-area containers evaluate analytically ($V(h) = A\cdot h / 1000$); variable-area `area_lookup_cm2(h)` containers use composite 5-point Gauss-Legendre quadrature (or user-supplied `volume_lookup_litres(h)`).

### 1.2 Strictly Causal Filtering & Timestamp-Aware Derivative ($\frac{dh}{dt}, \frac{dV}{dt}$)
1. **Past-Only Causal Outlier Filtering (`filter_water_level_series`):**
   - Future samples are never used (`centered_window=False` enforced).
   - Candidate observation $x_i$ is tested solely against previously accepted baseline observations in $\{x_j : j < i\}$ (excluding $x_i$ itself so extreme spikes never inflate either MAD or z-score variance).
   - Supports `outlier_method = "mad"` ($\text{scale} = \max(1.4826\cdot\text{MAD}_{\text{past}}, \text{mad\_floor\_cm})$) and `"zscore"` ($\text{scale} = \max(s_{\text{past}}, \text{mad\_floor\_cm})$), plus a consecutive-same-sign regime-shift guard and optional gap reset (`max_rate_sample_gap_s`).
   - In `evaluate_water_balance_series`, causal filtering executes once across the continuous time series before windowing so rejected spikes remain `NaN` across all overlapping windows.
2. **Timestamp-Aware OLS Slope (`estimate_ols_slope_window`):**
   $$\frac{dY}{dt} = \frac{\sum_{i=1}^{n} (t_i - \bar{t})(Y_i - \bar{Y})}{\sum_{i=1}^{n} (t_i - \bar{t})^2}$$
   enforcing `n >= rate_window_min_samples`, `time_span_s >= min_rate_time_span_s`, and optional `max_rate_sample_gap_s`.

### 1.3 Empirical Flow Calibration & Interval-Aligned Integration (ZJ-S201)
$$Q_{\text{registered}}(t)\;(\text{L/min}) = \frac{f_{\text{pulse}}(t)\;(\text{Hz}) \times 60}{K_{\text{pulses/L}}}$$
To prevent transient mismatch against $\frac{dV}{dt}$ during pump startup/shutdown, valid window flow readings $Q(t_k)$ are time-integrated over elapsed seconds into cumulative volume $U(t_k)$ (`interval_step` or `trapezoidal`) and differentiated using the exact same OLS slope operator as $V(t_k)$:
$$\bar{Q} = 60\cdot\mathcal{L}_t[U(t)]$$
Interval-level flow rules enforce `max_consecutive_missing_flow_samples = 1`, reject missing terminal/transition boundaries and missing samples during flow/pump transitions (`MISSING_REGISTERED_FLOW_DURING_TRANSITION`), permit single steady interior gaps strictly via steady midpoint without contradictory `"MISSING_REGISTERED_FLOW"` flags, never substitute missing flow with `0.0`, and reject `"trapezoidal"` across discontinuous pump transitions unless `allow_trapezoidal_across_transitions=True`.

### 1.4 Container Water-Balance Residual ($Q_{\text{unexplained}}$)
$$Q_{\text{unexplained}} = \bar{Q}_{\text{in}} - \bar{Q}_{\text{registered}} - \frac{dV}{dt}$$
For constant area $A$, $\frac{dV}{dt}\;(\text{L/min}) = 0.06 \cdot A_{\text{cm}^2} \cdot \left(\frac{dh}{dt}\right)_{\text{cm/s}}$; for `NO_REFILL` ($\bar{Q}_{\text{in}} = 0$), $Q_{\text{unexplained}} = -\frac{dV}{dt} - \bar{Q}_{\text{registered}}$. Negative residuals remain unclipped (`NEGATIVE_RESIDUAL` / `NORMAL`).

### 1.5 Uncertainty Propagation & Hysteresis Detection
$$\sigma_{Q_{\text{unexplained}}} = \sqrt{\sigma_{Q_{\text{in}}}^2 + \sigma_{Q_{\text{reg}}}^2 + \left(0.06\,A\,\sigma_{dh/dt}\right)^2 + \left(0.06\,\frac{dh}{dt}\,\sigma_A\right)^2}$$
Alerting uses configurable two-threshold persistence hysteresis: enter alert only after `min_persistence_windows` consecutive readings $\ge \max(\text{loss\_threshold\_lpm}, k\sigma)$; stay latched down to `release_threshold_lpm` (`release_threshold_fraction * enter_threshold` default `0.60`); clear after `release_persistence_windows` (`2` default) consecutive windows below release. Temporary `INSUFFICIENT_DATA` windows preserve `alert_active` and pause exceedance/release counters separately from `detection_status = INSUFFICIENT_EVIDENCE` until valid measurements resume or `max_insufficient_hold_windows` triggers `prolonged_loss_behavior` (`clear_to_stale` vs `hold_indefinitely`). `WaterBalanceConfig.recommended_production()` enables `min_persistence_windows=3`, `release_persistence_windows=2`, `mismatch_persistence_windows=2`, `max_insufficient_hold_windows=5`, and `require_uncertainty_for_alert=True` (all numeric values marked as uncalibrated defaults pending hardware characterization).

---

## 2. Explicit Unit Conventions

| Quantity | Field / Symbol | Unit |
|---|---|---|
| Ultrasonic distance & water height | `measured_distance_cm`, `h_cm` | `cm` (plus `water_height_m` in `m`) |
| Container cross-sectional area & volume | `cross_sectional_area_cm2`, `volume_at_height_litres` | `cm^2`, `m^2`, and `L` |
| Level & volume derivatives | `dh_dt_cm_per_s`, `dh_dt_m_per_s`, `storage_change_rate_lpm` | `cm/s`, `m/s`, `L/min` |
| Flow rates, residual, uncertainty | `registered_flow_lpm`, `refill_flow_lpm`, `estimated_unexplained_flow_lpm`, `residual_uncertainty_lpm` | `L/min` |
| Flow frequency & empirical constant | `pulse_frequency_hz`, `pulses_per_litre` | `Hz` (`pulses/s`), `pulses/L` |
| Pump electrical telemetry | `pump_current_a`, `pump_voltage_v` | `A`, `V` |

---

## 3. Sensor-Quality Rules & Equipment Anomaly Separation

Precedence: **`INVALID` (`SENSOR_FAULT`) > `INSUFFICIENT_DATA` (`INSUFFICIENT_EVIDENCE`) > Persistent Mismatch (`EQUIPMENT_ANOMALY`) > `SUSPECT` (`INSUFFICIENT_EVIDENCE`) > `VALID` (`NORMAL` / `POSSIBLE_UNEXPLAINED_LOSS`)**.

- **`SENSOR_FAULT` (`INVALID`):** Current distance out of bounds (`h < 0` or outside `[min_valid_distance_cm, max_valid_distance_cm]`), `>= max_invalid_level_fraction` bad level readings, continuous frozen sequence (`>= frozen_min_samples` over `>= frozen_min_duration_s`, reset cleanly by `NaN` or real level changes), time-aware implausible jump (`|\Delta h| > R_{\max}\Delta t + \text{noise}`), negative/over-range flow, or out-of-range INA219 voltage/current. Historical isolated bad geometry samples (`< max_invalid_level_fraction` with healthy latest sample) are logged as `HISTORICAL_BAD_LEVEL_SKIPPED` without poisoning subsequent windows.
- **`INSUFFICIENT_EVIDENCE`:** Missing measurements below required sample/coverage counts, excessive gap when `max_rate_sample_gap_s` is set, mixed `refill_state` transitions in window (`TRANSITION`), unknown/unmeasured refill, or transient unconfirmed mismatch below `mismatch_persistence_windows`.
- **`EQUIPMENT_ANOMALY`:** Persistent point-wise INA219 vs. ZJ-S201 discrepancy (`PUMP_ON_ZERO_FLOW_MISMATCH` or `PUMP_OFF_NONZERO_FLOW_MISMATCH` persisting `>= mismatch_persistence_windows`), distinct from both `SENSOR_FAULT` and `POSSIBLE_UNEXPLAINED_LOSS`. Normal pump startup/shutdown transitions classify cleanly as `PumpState.TRANSITION` without spurious mismatches.

---

## 4. Required Empirical Calibration Parameters & Limitations

Before physical deployment, measure and supply: `sensor_reference_height_cm`, `cross_sectional_area_cm2` / `area_lookup_cm2`, HC-SR04 `min/max_valid_distance_cm` & `mad_floor_cm`, ZJ-S201 `pulses_per_litre` & `zero_flow_deadband_hz`, INA219 ON/OFF current bands, and empirical $1\sigma$ bounds in `UncertaintyConfig`.  
Limitations: 1D flat free-surface assumption, no ambient air-temperature sound-speed compensation yet, uncalibrated default thresholds, and absence of live benchtop wet-test calibration in this offline software stage.

---

## 5. Automated Test Verification Results

- **Physics Unit & Regression Suites (`5` files):**  
  `python -m pytest tests/test_flow_calibration.py tests/test_water_level_filtering.py tests/test_sensor_quality.py tests/test_water_balance.py tests/test_physics_regression.py -v`  
  **Outcome:** **`43 passed, 0 failed`** (`1` `PytestRemovedIn10Warning`) in `2.30s`.
- **Complete Project Suite (`9` test files):**  
  `python -m pytest -v`  
  **Outcome:** **`67 passed, 0 failed`** (`6,399` warnings: `1` `PytestRemovedIn10Warning` from `anyio`, `6,398` NumPy 2.5 `joblib` unpickling `DeprecationWarning`s, `0` errors) in `110.70s` (`0:01:50`).
