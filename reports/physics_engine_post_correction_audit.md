# AQUATRACE — Independent Post-Correction Physics Engine Audit

**Audit Date:** 2026-12-11  
**Audit Type:** Strictly Read-Only Verification (`0` source, test, model, dataset, or config modifications)  
**Final Verdict:** **`READY WITH SPECIFIC LIMITATIONS`**

---

## 1. Audit Scope & Inspected Source Files

Directly inspected line-by-line without trusting prior reports as proof:
- `src/physics/calibration.py` (`407` lines)
- `src/physics/filtering.py` (`284` lines)
- `src/physics/sensor_quality.py` (`559` lines)
- `src/physics/water_balance.py` (`919` lines)
- `tests/test_physics_regression.py` (`527` lines, `17` test functions)
- `tests/test_flow_calibration.py`, `tests/test_water_level_filtering.py`, `tests/test_sensor_quality.py`, `tests/test_water_balance.py`

---

## 2. Verification of the Nine Original Defects (`PASS` / `FAIL` / `UNVERIFIED`)

| Defect ID | Original Defect | Result | Direct Verification Evidence |
|---|---|---|---|
| **A** | Temporal misalignment during pump startup/shutdown (`water_balance.py`) | **`PASS`** *(under default `interval_step`; see Limitation #2)* | `evaluate_water_balance_series` passes full window telemetry (`win[...]`) to `_evaluate_window_core`, integrating cumulative flow `U(t)` with OLS over identical valid level span (`L490–528, L863–887`). Irregular-timestamp shutdown & startup both return exact `0.0000 L/min` (`NORMAL`) under `"interval_step"`. |
| **B** | Boundary spike leakage in sliding windows (`filtering.py`, `water_balance.py`) | **`PASS`** | `evaluate_water_balance_series` runs causal `filter_water_level_series` once across the entire series (`L804`) before window slicing (`L829–830`). Probe/regression confirmed `-8.75 cm` spike stays `NaN` across all trailing windows (`0.0000 L/min`). |
| **C** | Frozen ultrasonic detection unreachable in series mode (`sensor_quality.py`, `water_balance.py`) | **`PASS`** *(with idle-duration caveat #4)* | `detect_frozen_runs` (`sensor_quality.py:167–206`) scans the continuous series independently (`water_balance.py:813`), resetting on `NaN` and valid changes, firing at sample `>= 10`. |
| **D** | Missing `EQUIPMENT_ANOMALY` separation & debounce (`sensor_quality.py`, `water_balance.py`) | **`PASS`** *(see Limitation #4 for low non-zero flow)* | `DetectionStatus.EQUIPMENT_ANOMALY` & `PumpState.TRANSITION` added; point-wise cross-checks debounced by `mismatch_persistence_windows` (`water_balance.py:583–601`), distinct from `SENSOR_FAULT` & `POSSIBLE_UNEXPLAINED_LOSS`. |
| **E** | Unscaled step-jump fault across long gaps (`sensor_quality.py`, `filtering.py`) | **`PASS`** *(requires `max_rate_sample_gap_s` set; see Limitation #3)* | `_check_implausible_jumps` scales bound as `R_max * dt + noise` (`L221–256`); explicit `max_rate_sample_gap_s` catches excessive gaps in `estimate_ols_slope_window` (`filtering.py:245–248`) and resets causal baseline (`L142–151`). |
| **F** | Variable container geometry endpoint bias (`calibration.py`, `water_balance.py`) | **`PASS`** *(for smooth/valid profiles; see Limitation #5)* | `volume_at_height_litres()` (`calibration.py:180–199`) uses composite 5-point Gauss-Legendre integration; `_compute_storage_and_area` (`water_balance.py:405–418`) takes OLS `dV/dt * 60` (`1e-6` accuracy verified on conical frustum). |
| **G** | Missing detection hysteresis (`water_balance.py`) | **`PASS` *(with Limitation #1 on interruption reset)* | Two-threshold enter/hold/release hysteresis (`release_threshold_lpm`/`fraction`, `release_persistence_windows`) implemented (`L621–678`) plus `WaterBalanceConfig.recommended_production()`. |
| **H** | Stale geometry contamination across windows (`sensor_quality.py`) | **`PASS`** | Only current-sample geometry faults or `>= max_invalid_level_fraction` raise `INVALID`; historical bad samples log `HISTORICAL_BAD_LEVEL_SKIPPED` without degrading healthy follow-up windows (`L319–325`). |
| **I** | Spike self-masking in `outlier_method="zscore"` (`filtering.py`) | **`PASS`** | Sample `i` is tested strictly against past accepted observations `< i` (`L153–194`); extreme `+500 cm` spike (`zscore`) rejected without inflating baseline mean/std. |

---

## 3. Detailed Audit Findings Across All Ten Requirements

1. **Flow Integration & Temporal Alignment:**
   - Default `flow_integration_mode="interval_step"` treats $Q_k$ as interval-average flow over $(t_{k-1}, t_k]$ and matches level change $\Delta h_k$ over the same subinterval via OLS on $U(t_k)$ and $V(t_k)$. Under **irregular timestamps** (`[0, 2, 7, 10, 16, 21, 25, 32] s`), both startup and shutdown gave exact **`0.0000 L/min`** (`NORMAL`).
   - However, under `flow_integration_mode="trapezoidal"`, the same startup probe produced **`+0.3555` to `+0.7530 L/min`** and emitted false **`POSSIBLE_UNEXPLAINED_LOSS`** across windows `3–7`.
   - Missing interior flow during a pump transition (`[6.0, 6.0, 6.0, NaN, 0.0]`) passes `coverage = 0.8 >= 0.6`, stretching `0.0` across a `10s` interval (`2.914 vs -4.8 L/min` storage) and triggering a `+1.886 L/min` false `POSSIBLE_UNEXPLAINED_LOSS`. Furthermore, 1-missing-sample valid windows still emit `'MISSING_REGISTERED_FLOW'` alongside `'PARTIAL_MISSING_REGISTERED_FLOW'` in `quality_flags` (`water_balance.py:486–488`).
2. **Zero Flow vs. Missing Flow:**
   - Genuine `0.0 Hz` returns `flow_lpm=0.0, is_valid=True`. `None`/`NaN` returns `is_valid=False` (`MISSING_OR_NONFINITE_FREQUENCY` / `MISSING_REGISTERED_FLOW`) and is never zero-filled.
   - Verified hazard: setting `min_valid_frequency_hz > 0.0` (e.g., `1.0 Hz`) rejects genuine `0.0 Hz` idle pump states as `FREQUENCY_BELOW_MIN_VALID` (`INVALID`), and `zero_flow_deadband_hz = 3.0 Hz` at `450 pulses/L` masks `0.267 L/min` real low flow as `0.0`. Both must remain `0.0` or empirically bounded.
3. **Causal Filtering & Step Recovery:**
   - Verified future invariance (`h_a[:4]` vs `h_b[:4]` identical to machine precision under divergent future trajectories).
   - Sustained step `[60,60,60,60] -> [50]*6` rejects 2 transient samples (`idx 4,5`), then resets and accepts `[50]*4` at `idx >= 6`.
   - Warmup samples (`idx < min_median_samples`) cannot be outlier-checked causally; and when `max_rate_sample_gap_s=None` (default), post-60s-gap samples `[70s, 75s]` in `offsets=[0,5,10,70,75,80]` are falsely flagged `is_outlier=True` (`valid_level_samples=4` instead of `6`), resetting only on the 3rd post-gap sample.
4. **Frozen Sensor Detection:**
   - Continuous tracker catches 12+ frozen rows with `window_size=5`, resets on `NaN` (`[50]*6 + [NaN] + [50]*8` -> all `False`), and clears immediately once movement resumes.
   - **Caveat:** A legitimate `15`-sample quiescent idle tank (`PumpState.OFF, Q_reg=0, d=45.0*15`) triggers **`SENSOR_FAULT`** at `idx=9..14` under default `frozen_min_duration_s=0.0, frozen_tolerance_cm=0.0` because resting flatness is not gated by `frozen_min_duration_s` exceeding normal idle intervals or by real hardware acoustic jitter.
5. **Hysteresis & Persistence State:**
   - Enter/hold/release states verified via isolated handoff (`NORMAL -> TRANSIENT -> POSSIBLE_UNEXPLAINED_LOSS -> HYSTERESIS_HOLD -> HYSTERESIS_RELEASE_PENDING -> HYSTERESIS_RELEASED`), **except** `test_16` does not exercise continuous `evaluate_water_balance_series`.
   - **Remaining Defect Discovered:** In `water_balance.py:571–605`, when an active alert (`alert_active=True, ex=5`) encounters a single `INSUFFICIENT_DATA` window (`idx=7`), `alert_active` resets unconditionally to `False` and `consecutive_exceedances` resets to `0`. Upon recovery at `idx=9`, an ongoing leak drops back to `NORMAL (ex=1)`. Also, a single invalid ultrasonic reading (`idx=7`) caused `2` subsequent windows (`idx 8, 9` with `window_size=3`) to emit `INSUFFICIENT_EVIDENCE` because the dropped `NaN` left `< 3` samples.
6. **Equipment Anomaly Classification:**
   - `Pump ON + zero flow` (`1.8 A, 0.0 L/min`) debounces at `idx=2` (`SUSPECT / INSUFFICIENT_EVIDENCE`) and transitions cleanly at `idx=3` (`EQUIPMENT_ANOMALY`), recovering back to `NORMAL` (`consecutive_mismatches=0`) when normal `6.0 L/min` flow resumes. `Pump OFF + 2.4 L/min` classifies `EQUIPMENT_ANOMALY`. Pump startup/shutdown transitions stay `PumpState.TRANSITION` without spurious mismatches. Missing INA219 and missing flow return `INSUFFICIENT_EVIDENCE`.
   - **Gap:** `Pump ON` (`1.5 A`) with abnormally low nonzero flow (`0.2 L/min > stall_flow_threshold_lpm = 0.05`) passes cleanly as **`VALID / NORMAL`** because no minimum expected running-flow threshold exists separately from `stall_flow_threshold_lpm`.
7. **Time-Aware Plausibility & Long Gaps:**
   - Physically plausible `30 cm` drop over a `60s` gap (`0.5 cm/s < 5.0 cm/s`) passes plausibility without `IMPLAUSIBLE_LEVEL_CHANGE`. Explicit `max_rate_sample_gap_s=30.0` stops OLS across the `60s` dropout (`SAMPLING_GAP_EXCEEDS_MAX` -> `INSUFFICIENT_EVIDENCE`). Default `max_rate_sample_gap_s=None` allows OLS across arbitrarily long blackouts.
8. **Variable Geometry (`volume_at_height_litres()`):**
   - Exact on constant cylinders and smooth conical frustum (`< 1e-6 L/min` error), bounded cleanly at `h=0` (`0.0 L`) and `h=H_max` (`150.0 L`), and rejects `h < 0` or `h > H_max` with `ValueError`.
   - **Gaps:** Stepped wall (`A=1000` for `h<50`, `2000` for `h>=50`) incurs `-0.2292 L` error at `V(75)` due to fixed `subintervals=8` Gauss-Legendre integration across the jump; user-supplied non-monotonic `volume_lookup_litres` (`V(60)=70` after decreasing slope) is NOT rejected by `volume_at_height_litres()` itself and triggers an unhandled `ValueError` in `area_at_height_cm2(mean_height_cm)` inside `estimate_water_balance`.
9. **Water-Balance Mathematical Invariants:**
   - Independently verified all invariants: registered extraction -> `0.0000`, unmonitored pump-off -> `+3.0000`, simultaneous -> `+2.5000`, measured refill -> `0.0000`, unknown/unmeasured refill -> `None` (`INSUFFICIENT_EVIDENCE`), negative residual -> `-1.2000` unclipped (`NORMAL`), sensor faults -> `SENSOR_FAULT`, missing flow + active INA219 (`1.6 A`) -> `None` (`PumpState.ON`, `INSUFFICIENT_EVIDENCE`), confirming INA219 never substitutes for volumetric flow.
10. **Regression Suite Integrity:**
    - `test_03..test_06`, `test_08`, `test_13..test_15`, and `test_19` assert exact numerical residuals alongside status. However, `test_16` does not assert numerical `estimated_unexplained_flow_lpm` or run via `evaluate_water_balance_series`, and `test_11` asserts status without checking that `2` of its `3` post-gap readings (`valid_level_samples=4/6`) were discarded by causal amplitude filtering.

---

## 4. Exact Test Commands & Execution Results

1. **Original Physics Unit Tests (`4` files):**  
   `python -m pytest tests/test_flow_calibration.py tests/test_water_level_filtering.py tests/test_sensor_quality.py tests/test_water_balance.py -v`  
   **Result:** **`23 passed, 0 failed`**, `1` warning (`PytestRemovedIn10Warning`), `2.81s`.
2. **New Physics Regression Suite (`1` file):**  
   `python -m pytest tests/test_physics_regression.py -v`  
   **Result:** **`17 passed, 0 failed`**, `1` warning (`PytestRemovedIn10Warning`), `3.30s`.
3. **Complete Project Suite (`9` files):**  
   `python -m pytest -v`  
   **Result:** **`64 passed, 0 failed`**, `6,399` warnings (`1` `PytestRemovedIn10Warning`, `6,398` NumPy 2.5 `joblib` unpickling `DeprecationWarning`s), `213.12s` (`0:03:33`).

---

## 5. Summary of Remaining Defects & Reproducible Examples

1. **`MEDIUM` — Active Alert State Wiped on Temporary `INSUFFICIENT_DATA` (`water_balance.py:571–582`):** Ongoing `+2.0 L/min` loss (`alert_active=True, ex=5`) encounters 2 missing flows at `idx 6–7` (`INSUFFICIENT_EVIDENCE`), resetting `alert_active=False, ex=0` so `idx=9` resets to `NORMAL (ex=1)`.
2. **`MEDIUM` — Flow Step Distortion Under `"trapezoidal"` Mode or Partial Flow NaN (`water_balance.py:338–341, 486–488`):** Irregular pump startup under `trapezoidal` emits `+0.3555..+0.7530 L/min -> POSSIBLE_UNEXPLAINED_LOSS`; missing interior flow during pump stop `[6,6,6,NaN,0]` stretches `0` over `10s` (`+1.886 L/min` false loss); and `1-NaN` valid flow logs contradictory `MISSING_REGISTERED_FLOW` flag alongside `VALID`.
3. **`LOW/MEDIUM` — Post-Gap False Outlier Masking Without `max_rate_sample_gap_s` (`filtering.py:141–151`):** With default `max_rate_sample_gap_s=None`, `t=70s, 75s` after a `60s` drain gap (`0.5 cm/s`) are discarded (`valid_level_samples=4/6`).
4. **`LOW/MEDIUM` — Quiescent Resting Tank Triggering Frozen `SENSOR_FAULT` & No Low-Flow Threshold (`sensor_quality.py:167–206, 462`):** `15` identical `[45.0]*15` pump-OFF samples trigger `SENSOR_FAULT` at `idx 9` when `frozen_min_duration_s=0.0`; `Pump ON (1.5 A)` + `0.2 L/min` returns `VALID / NORMAL`.
5. **`LOW` — Stepped Variable Geometry Accuracy & Non-Monotonic Validation (`calibration.py:56–75, 180–199`):** Stepped tank incurs `-0.229 L` error at `V(75)`; non-monotonic `volume_lookup_litres` is unchecked in `volume_at_height_litres()` and raises unhandled `ValueError` inside `estimate_water_balance`.

---

## 6. Final Verdict: **`READY WITH SPECIFIC LIMITATIONS`**

The corrected `src/physics/` engine resolves the critical temporal-alignment, sliding-spike, continuous-frozen, and hysteresis-core bugs and **can serve as the foundation for downstream hardware feature engineering**, **provided the caller enforces these specific operational guardrails**:
1. Keep default `flow_integration_mode="interval_step"` aligned with pulse-window ESP32 sampling (avoid `"trapezoidal"` across sharp pump switching).
2. Configure `max_rate_sample_gap_s` explicitly (to prevent silent post-gap outlier rejection and span blackouts) and set `frozen_min_duration_s` / `frozen_tolerance_cm` above legitimate quiescent idle jitter.
3. Preserve/debounce `alert_active` across brief `INSUFFICIENT_DATA` blips downstream if continuous alarm latching through telemetry dropouts is required, and configure `stall_flow_threshold_lpm` empirically if choked/low-flow pump anomalies must be flagged.
4. Perform complete benchtop physical calibration (`ContainerGeometry`, `pulses_per_litre`, INA219 bands, and `UncertaintyConfig`) before enabling live hardware alerts.
