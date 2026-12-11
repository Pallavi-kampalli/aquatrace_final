# AQUATRACE — Physics Engine Independent Code Audit

**Audit Date:** 2026-12-11  
**Files Audited:** `src/physics/{calibration.py, filtering.py, sensor_quality.py, water_balance.py}`, `tests/{test_flow_calibration.py, test_water_level_filtering.py, test_sensor_quality.py, test_water_balance.py}`, and `reports/physics_engine_design.md`.  
**Non-Modification Guarantee:** Zero edits were made to `src/physics/`, ML models, synthetic/real datasets, or tests during this audit.

---

## Executive Audit Scorecard

| Audit Area | Verdict | Core Summary |
|---|---|---|
| **1. Mathematical Core & Unit Conversions** (steady-state / single-window) | **`PASS`** (Minor gap on variable area) | HC-SR04 inversion, unit conversions ($0.06\,\text{L/min}$ per $\text{cm}^3/\text{s}$), ZJ-S201 formula, sign convention, unclipped negative residuals, and quadrature uncertainty propagation match hand-worked math. |
| **2. Temporal Alignment & Rolling Windowing** | **`FAIL`** | **Two `HIGH` defects in `evaluate_water_balance_series`:** (a) scalar flow/refill/pump telemetry from row `idx` is paired against multi-step OLS $dh/dt$ over `[idx-W+1..idx]`; (b) re-slicing `win` before `filter_water_level_series` causes boundary outlier leakage into OLS. |
| **3. Sensor-Quality Logic** | **`NEEDS REVIEW`** | **One `HIGH` defect + two `MEDIUM` gaps:** (a) `_check_frozen_readings` (`frozen_min_samples=10`) is dead in `evaluate_water_balance_series` (`window_size=5`); (b) lacks explicit `EQUIPMENT_ANOMALY` separation from `INSUFFICIENT_EVIDENCE`; (c) unscaled `max_single_step_jump_cm` can misclassify normal post-gap level change. |
| **4. Detection Thresholding & Hysteresis** | **`NEEDS REVIEW`** | Default `min_persistence_windows=1` allows 1 noisy/boundary window to trigger `POSSIBLE_UNEXPLAINED_LOSS`; no release hysteresis; fallback to fixed `0.25 L/min` when uncertainty is unavailable. |
| **Foundation Readiness for Hardware Feature Engineering** | **`NEEDS REVIEW` (Hold until Fixes Applied)** | Single-window formulas (`calibration.py`, OLS in `filtering.py`) are mathematically sound, **but `evaluate_water_balance_series` is NOT yet safe** for generating sliding-window hardware ML features until Defects #1, #2, and #5 are fixed. |

---

## 1. Mathematical Correctness Verification

### Verified Equation-by-Equation Audit
1. **HC-SR04 Distance-to-Height Conversion (`src/physics/calibration.py:distance_cm_to_height_cm`, L121–176):** **`PASS`**
   - Computes $h_{\text{cm}} = H_{\text{sensor,cm}} - d_{\text{measured,cm}}$ and $h_{\text{m}} = h_{\text{cm}}/100$.
   - Explicitly rejects `None`/`NaN`/`inf`, distances outside `[min_valid_distance_cm, max_valid_distance_cm]`, and `h_cm < 0` (`IMPOSSIBLE_WATER_HEIGHT`) without substituting values.
2. **Constant & Variable Container Geometry (`src/physics/calibration.py:ContainerGeometry`, L39–108; `src/physics/water_balance.py:estimate_water_balance`, L268–302):** **`NEEDS REVIEW` (Constant `PASS`, Variable `MEDIUM` gap)**
   - Constant area `cross_sectional_area_cm2 > 0` converts to $\text{m}^2$ via `/ 10_000.0`.
   - For `area_lookup_cm2(height_cm)`, `water_balance.py:271` evaluates $A(h_{\text{latest}})$ at the window endpoint while `dh/dt` is the OLS average across the entire window, rather than evaluating at window mean height $\bar{h}$ or computing $dV/dt$. Also untested inside `estimate_water_balance`.
3. **Flow-Meter Calibration (`src/physics/calibration.py:FlowMeterCalibration`, L199–273):** **`PASS`**
   - Implements $\text{flow\_lpm} = f_{\text{pulse}} \times 60 / \text{pulses\_per\_litre}$, requires positive empirical `pulses_per_litre`, rejects negative/over-range/non-finite frequencies, and handles optional `zero_flow_deadband_hz`.
4. **Unit Conversions & Residual Formula (`src/physics/water_balance.py:estimate_water_balance`, L297–311):** **`PASS`**
   - `CM3_PER_S_TO_LPM = 60.0 / 1_000.0 = 0.06`. Checks dimensional identity: $(A_{\text{m}^2} \cdot \dot{h}_{\text{m/s}} \cdot 60{,}000) \equiv (10^{-4}A_{\text{cm}^2})(10^{-2}\dot{h}_{\text{cm/s}})(6\times 10^4) = 0.06\,A_{\text{cm}^2}\,\dot{h}_{\text{cm/s}}$.
   - Evaluates `q_unexplained = q_in_lpm - q_reg_lpm - storage_rate_lpm` with upward $h$ ($\dot{h} < 0 \implies S < 0$), preserving negative residuals verbatim (`L340–347`).
5. **Uncertainty Propagation (`src/physics/filtering.py`, L224–228; `src/physics/water_balance.py:compute_residual_uncertainty_lpm`, L123–173):** **`PASS`**
   - Propagates $\sigma_{dh/dt} = \sigma_h / \sqrt{S_{tt}}$ when `water_level_sigma_cm` is supplied, and quadrature $\sigma_Q = \sqrt{\sigma_{Q_{\text{in}}}^2 + \sigma_{Q_{\text{reg}}}^2 + (0.06 A \sigma_{dh/dt})^2 + (0.06 \dot{h}\sigma_A)^2}$. Returns `None` if any active component uncertainty is missing.

### Independently Hand-Worked Numerical Example (Cylindrical Rig)
- **Given:** $r = 25\text{ cm} \implies A = \pi(25)^2 = 1963.495408\text{ cm}^2$, $H_{\text{sensor}} = 110\text{ cm}$, $K = 480\text{ pulses/L}$, $f_{\text{pulse}} = 32.0\text{ Hz}$, measured $Q_{\text{in}} = 1.5\text{ L/min}$, distance increases $+0.04\text{ cm/s}$ ($dh/dt = -0.04\text{ cm/s}$). Uncertainties: $\sigma_{dh/dt} = 0.004\text{ cm/s}$, $\sigma_A = 30\text{ cm}^2$, $\sigma_{Q_{\text{reg}}} = 0.08\text{ L/min}$, $\sigma_{Q_{\text{in}}} = 0.06\text{ L/min}$.
- **Hand Calculation:**
  - $Q_{\text{registered}} = 32.0 \times 60 / 480 = 4.0\text{ L/min}$
  - $S = A \frac{dh}{dt} = 0.06 \times 1963.495408 \times (-0.04) = -4.712389\text{ L/min}$
  - $Q_{\text{unexplained}} = 1.5 - 4.0 - (-4.712389) = +2.212389\text{ L/min}$
  - $\sigma_Q = \sqrt{0.06^2 + 0.08^2 + (0.06 \times 1963.495408 \times 0.004)^2 + (0.06 \times (-0.04) \times 30)^2} = \sqrt{0.0036 + 0.0064 + 0.222066 + 0.005184} = 0.487083\text{ L/min}$
- **Observed Code Output:** `Q_reg = 4.0`, `S = -4.712389`, `Q_unexplained = 2.212389`, `sigma_Q = 0.487083`, `POSSIBLE_UNEXPLAINED_LOSS`. **Exact agreement to 6+ decimal places.**

---

## 2. Temporal Alignment Audit — **`FAIL`**

1. **`HIGH` Defect #1 — Single-Point Flow/Pump/Refill Paired Against Multi-Point $dh/dt$ (`water_balance.py:417–449`, `estimate_water_balance`, L198–215):**
   - `dh/dt` is computed over the trailing window `win = work.iloc[start : idx + 1]`, while `registered_flow_lpm`, `registered_pulse_frequency_hz`, `refill_flow_lpm`, `refill_state`, `pump_current_a`, and `pump_voltage_v` are read solely from the terminal row `work.iloc[idx]`. Furthermore, `estimate_water_balance` accepts only scalar flow/current/refill values.
   - **Reproduced Failure:** On a steady `6.0 L/min` registered draw (`t=0..20s`) followed by normal pump shutdown at `t=25s` (`idx=5`, `Q_reg=0.0`, `I=0.0`, `d=31.0 -> 31.0`), `evaluate_water_balance_series` computes `dh/dt` across `[t=5..25s]` while reading `Q_reg(t=25s)=0.0`, returning **`Q_unexplained = +4.8 L/min` (`VALID`, `POSSIBLE_UNEXPLAINED_LOSS`)**—a guaranteed false alarm on normal pump shutdowns and step changes.
   - **Expected & Proposed Fix:** Time-average (via trapezoidal weights on $\Delta t$) `registered_flow_lpm` and `refill_flow_lpm` over the exact interval `[t_start, t_end]` matching `dh/dt`, and gate/invalidate mixed `refill_state` transitions within a window.

2. **`HIGH` Defect #2 — Boundary Spike Leakage from Window Re-Slicing (`water_balance.py:419, 434`; `filtering.py:118–145`):**
   - `evaluate_water_balance_series` slices `win` to `window_size=5` *before* calling `filter_water_level_series`. Inside `win`, indices `0` and `1` have fewer than `min_median_samples=3` points, so `rolling_med` is `NaN` and `is_outlier[0:2]` is unconditionally `False`.
   - **Reproduced Failure:** For normal `6.0 L/min` pumping (`d = 30.0 + 0.05*t`) with **one** `-8.75 cm` ultrasonic spike at `idx=4`:
     - At `idx=4, 5, 6`: outlier is rejected (`Q_unexplained = 0.0`, `NORMAL`).
     - At `idx=7, 8`: the same spike shifts to positions `1` and `0` of `win`, escapes `is_outlier`, distorts OLS leverage at the window start, and produces **`+21.6 L/min` (`POSSIBLE_UNEXPLAINED_LOSS`) at `idx=7` and `+43.2 L/min` at `idx=8`!**
   - **Expected & Proposed Fix:** Run causal `filter_water_level_series` once on the continuous time series before windowing OLS (or pass a `rolling_median_window - 1` causal lookback prefix and compute `dh/dt` over the trailing target window only).

3. **`MEDIUM` Defect #3 — No Maximum Sampling Gap Guard (`filtering.py:181–208`; `water_balance.py`):**
   - `estimate_level_rate_window` checks `time_span_s >= min_rate_time_span_s` (`1.0 s`) with no `max_gap_s` check. A multi-minute telemetry dropout inside a 5-point window yields a chord OLS slope across dead time while assuming continuous steady flow.
   - **Checked Passing Aspects:** `centered_window=False` ensures rolling windows do not leak future readings; irregular timestamps use exact `(ts - ts[0]).total_seconds()` without interpolating missing readings (`PASSED`).

---

## 3. Sensor-Quality Audit — **`NEEDS REVIEW`**

1. **`HIGH` Defect #4 — Frozen Sensor Detection Unreachable in `evaluate_water_balance_series` (`sensor_quality.py:163–170`; `water_balance.py:394`):**
   - `SensorQualityConfig.frozen_min_samples = 10` while `evaluate_water_balance_series` slices each window to `window_size = 5`. Thus `len(valid) < 10` is permanently `True` inside `assess_sensor_quality`.
   - **Reproduced Failure:** 12 consecutive bit-identical `40.0 cm` readings (`t=0..22s`) evaluate to **`VALID` / `NORMAL` with zero quality flags** under default `evaluate_water_balance_series`.
   - **Proposed Fix:** Track consecutive frozen level samples on the full continuous series (or pass lookback state across windows) independently of the regression `window_size`.

2. **`MEDIUM` Defect #5 — Missing `EQUIPMENT_ANOMALY` Status & No Flow/Pump Mismatch Persistence (`sensor_quality.py:46–50, 312–320`; `water_balance.py:324–327`):**
   - Pump ON + zero registered flow (`PUMP_ON_ZERO_FLOW_MISMATCH`) and pump OFF + nonzero flow (`PUMP_OFF_NONZERO_FLOW_MISMATCH`) correctly avoid triggering `SENSOR_FAULT` or `POSSIBLE_UNEXPLAINED_LOSS`, mapping to `SUSPECT` -> `INSUFFICIENT_EVIDENCE`.
   - However, `DetectionStatus` lacks an explicit `EQUIPMENT_ANOMALY` state, collapsing genuine hydraulic/pump equipment faults (dry-run/stuck valve/siphon) into the same bucket as missing telemetry (`INSUFFICIENT_EVIDENCE`), and evaluates mismatches on single-sample instantaneous cutoffs with no debounce for temporary flow fluctuations.

3. **`MEDIUM` Defect #6 — Unscaled Step-Jump Check Confuses Telemetry Gaps with Faults (`sensor_quality.py:188–190`):**
   - `_check_implausible_jumps` enforces fixed `abs(dh) > max_single_step_jump_cm` (`25.0 cm`) without scaling by `dt`. Normal slow draining across a 60s dropout (`0.5 cm/s * 60s = 30 cm > 25 cm`, well below `5.0 cm/s`) falsely flags `IMPLAUSIBLE_LEVEL_CHANGE` (`INVALID` / `SENSOR_FAULT`).

4. **`LOW` Defect #7 — Window Memory Contamination After One Bad Geometry Reading (`sensor_quality.py:242–249`):**
   - One bad HC-SR04 reading keeps `geometry_bad >= 1` for the next `window_size - 1` windows, forcing `SUSPECT` (`INSUFFICIENT_EVIDENCE`) across healthy subsequent readings even though the bad reading is already `NaN`.

5. **Checked Correct Behaviors:** Missing ultrasonic (`INSUFFICIENT_DATA`), unknown/unmeasured refill (`INSUFFICIENT_DATA`, `INSUFFICIENT_EVIDENCE`), simultaneous refill + pumping (`VALID`), and `INVALID` -> `SENSOR_FAULT` (never `POSSIBLE_UNEXPLAINED_LOSS`) all behave as intended. Note minor flaw in `filtering.py:134–140`: `outlier_method="zscore"` mixes `rolling_med` with spike-inflated `rolling_std` (`"mad"` default is unaffected).

---

## 4. Detection & Hysteresis Audit — **`NEEDS REVIEW`**

- **Persistence Thresholds (`water_balance.py:69, 348–357`):** Default `min_persistence_windows = 1` disables persistence unless overridden; single-window exceedances immediately trigger `POSSIBLE_UNEXPLAINED_LOSS`.
- **Single Bad Sample Can Create Alert:** Because of Defect #2 (boundary outlier leakage in `evaluate_water_balance_series`) combined with `min_persistence_windows = 1` and Defect #1 (shutdown mismatch), a single noisy sample or normal pump stop produces `POSSIBLE_UNEXPLAINED_LOSS`.
- **Detection Hysteresis (`water_balance.py:348–362`):** **Missing (`MEDIUM` Defect #8).** There is no lower clear threshold or release count; values dithering around `effective_threshold` reset `consecutive = 0` immediately and chatter between `NORMAL` and `POSSIBLE_UNEXPLAINED_LOSS`.
- **Uncertainty-Based & Unavailable Uncertainty Decisions:** Correctly applies `max(loss_threshold_lpm, uncertainty_sigma_multiplier * residual_uncertainty_lpm)` when uncertainty exists, preserves `NEGATIVE_RESIDUAL`, maps `INVALID`/`SUSPECT` away from loss alerts, and supports `require_uncertainty_for_alert=True` (though `False` default falls back to fixed `0.25 L/min` when uncalibrated).

---

## 5. Verdict: Hardware Readiness & Required Physical Calibration

- **Safe as Foundation for Hardware Feature Engineering?** **`NEEDS REVIEW` (Hold until Defects #1, #2, #4/5, #6 are resolved).**  
  The core equations in `calibration.py` and single-window OLS math in `filtering.py` are mathematically clean (`PASS`). However, `evaluate_water_balance_series` (the exact batch sliding-window entry point needed to compute hardware trial features) suffers from flow/derivative temporal misalignment, boundary spike leakage into OLS, and dead frozen-sensor detection (`FAIL`). Fixing those requires user approval after reviewing this report.
- **Physical Calibration Still Required:** `sensor_reference_height_cm`, `cross_sectional_area_cm2` (verified via volumetric fill test), HC-SR04 deadband/noise floor (`min/max_valid_distance_cm`, `mad_floor_cm`), ZJ-S201 `pulses_per_litre` & `zero_flow_deadband_hz` across pump operating heads, INA219 idle/load currents (`pump_on/off_current_threshold_a`), and empirical $1\sigma$ values in `UncertaintyConfig`.

---

## 6. Full Existing Test Suite Results

- **Command:** `python -m pytest -v`
- **Result:** **`47 passed, 0 failed`** (`6,399` warnings, `0` errors) in `168.86s` (`0:02:48`).
  - `tests/test_flow_calibration.py`: `4 passed`
  - `tests/test_water_level_filtering.py`: `3 passed`
  - `tests/test_sensor_quality.py`: `4 passed`
  - `tests/test_water_balance.py`: `12 passed`
  - `tests/test_models_and_leakage.py`: `7 passed`
  - `tests/test_real_telangana.py`: `5 passed`
  - `tests/test_seasonal_rainfall.py`: `4 passed`
  - `tests/test_telangana_investigation.py`: `3 passed`
  - `tests/test_telangana_monthly_analyzer.py`: `5 passed`
- **Warnings (`6,399`):** `1` `PytestRemovedIn10Warning` (`anyio` `CallSpec2`) and `6,398` NumPy 2.5 `DeprecationWarning`s from `joblib/numpy_pickle.py:207`.
- **Audit Note on Tests:** Existing tests pass only because each failure mode was tested in single-window isolation rather than across stateful transients (mid-window pump transitions, boundary spikes sliding through `evaluate_water_balance_series`, and long frozen telemetry runs).
