# AQUATRACE — Final Blocking Physics Corrections Report

**Report Date:** 2026-12-11  
**Audit Reference:** `reports/physics_engine_post_correction_audit.md`  
**Modified Source Files:** `src/physics/sensor_quality.py`, `src/physics/water_balance.py`  
**Updated Tests:** `tests/test_physics_regression.py` (`test_21`, `test_22`, `test_23`)  
**Non-Modification Guarantee:** Existing ML models (`models/*`), synthetic/real Telangana datasets, Telangana monthly analyzer, firmware, and backend modules remain completely untouched.

---

## 1. Defect 1: Active Alert Preservation During Temporary `INSUFFICIENT_DATA`

### Root Cause
Previously (`water_balance.py:571–605`), encountering a single `QualityStatus.INSUFFICIENT_DATA` window while an unexplained-loss alert was active (`alert_active=True`) unconditionally reset `alert_active=False` and `consecutive_exceedances=0`, erasing hysteresis continuity across temporary telemetry dropouts.

### Exact Correction Implemented (`src/physics/water_balance.py`)
- **Configuration (`WaterBalanceConfig`):** Added `max_insufficient_hold_windows: int | None = 5` and `prolonged_loss_behavior: Literal["clear_to_stale", "hold_indefinitely"] = "clear_to_stale"`.
- **State Continuity (`WaterBalanceResult` & `evaluate_water_balance_series`):** Added `consecutive_insufficient_windows: int` (passed via `prior_insufficient`) and helper `_pause_on_insufficient(...)`:
  1. Current window's `detection_status` always reports **`DetectionStatus.INSUFFICIENT_EVIDENCE`** and `estimated_unexplained_flow_lpm` remains **`None`** whenever current telemetry is unavailable.
  2. When `alert_currently_active=True` and outage duration `< max_insufficient_hold_windows` (or `prolonged_loss_behavior == "hold_indefinitely"`), `alert_active` stays **`True`**, `persistence_status` becomes `"ALERT_PAUSED_INSUFFICIENT_DATA"`, and neither `consecutive_exceedances` nor `consecutive_below_release` is modified.
  3. Once valid telemetry returns, evaluation resumes inside the active hysteresis branch (`POSSIBLE_UNEXPLAINED_LOSS` immediately if residual persists, or counts cleanly toward `release_persistence_windows` if extraction stopped).
  4. When prolonged insufficiency reaches `>= max_insufficient_hold_windows` under `"clear_to_stale"`, stale latch resets cleanly (`alert_active=False`, `consecutive_exceedances=0`, `persistence_status="PROLONGED_TELEMETRY_LOSS_CLEARED"`).

---

## 2. Defect 2: Partial Missing Flow & Transition Interval Safety

### Root Cause
Previously:
1. `_aggregate_interval_flow_lpm` dropped `NaN` rows first and computed `np.diff(t_vals)`, stretching valid post-gap flow (e.g. `0.0`) across a preceding interval with unknown flow during transitions (`[6, 6, 6, NaN, 0]` yielded `+1.886 L/min` false `POSSIBLE_UNEXPLAINED_LOSS`).
2. `flow_integration_mode="trapezoidal"` integrated across discontinuous pump ON/OFF transitions (`PumpState.TRANSITION`), creating `+0.3555..+0.7530 L/min` startup bias.
3. Valid 1-missing-sample flow windows redundantly emitted `"MISSING_REGISTERED_FLOW"` alongside `"PARTIAL_MISSING_REGISTERED_FLOW"`.

### Exact Correction Implemented (`src/physics/sensor_quality.py`, `src/physics/water_balance.py`)
- Added `_evaluate_flow_interval_coverage(...)` enforced uniformly for both `REGISTERED_FLOW` and `MEASURED_REFILL_FLOW`:
  - Rejects `> max_consecutive_missing_flow_samples` (`1` default) with `MISSING_CONSECUTIVE_*_SAMPLES` -> `INSUFFICIENT_EVIDENCE`.
  - Rejects missing terminal/window-boundary flow (`idx == n - 1` under `interval_step`; either boundary `0` or `n - 1` under `trapezoidal`), missing flow at a pump-state transition boundary (`MISSING_*_AT_TRANSITION_BOUNDARY`), and missing interior flow bordering a pump or flow step (`|next_q - prev_q| > steady_flow_transition_tolerance_lpm` or pump state change -> `MISSING_*_DURING_TRANSITION`).
  - Only allows a single non-consecutive interior gap strictly during verified steady flow and steady pump state (midpoint fill without interval stretching), removing contradictory `"MISSING_REGISTERED_FLOW"` flags when `flow_valid=True` (`"PARTIAL_MISSING_REGISTERED_FLOW"` only).
  - Genuine `0.0 Hz` / `0.0 L/min` observations remain `VALID` (`0.0 L/min`) cleanly separated from `None`/`NaN`.
- Added **`allow_trapezoidal_across_transitions: bool = False`** on `WaterBalanceConfig`: rejects `"trapezoidal"` windows containing discontinuous pump transitions (`UNSAFE_TRAPEZOIDAL_ACROSS_TRANSITION` -> `INSUFFICIENT_EVIDENCE`) unless explicitly opted in, while `"interval_step"` handles irregular startup/shutdown cleanly (`0.0000 L/min`, `NORMAL`).

---

## 3. Regression Tests & Exact Project Verification

Added 3 comprehensive end-to-end regression tests (`test_21`, `test_22`, `test_23`) in `tests/test_physics_regression.py` verifying:
- Irregular-timestamp pump startup/shutdown under `interval_step` (`0.0000 L/min`, `NORMAL`) vs `trapezoidal` safety gate (`INSUFFICIENT_EVIDENCE`, then `NORMAL` once steady ON)
- One missing steady interior flow (`VALID`, clean flag without `"MISSING_REGISTERED_FLOW"`), one missing transition flow (`INSUFFICIENT_EVIDENCE`), multiple consecutive missing flows (`INSUFFICIENT_EVIDENCE`), missing terminal/transition-start boundary flow (`INSUFFICIENT_EVIDENCE`), and genuine `0.0 Hz` idle flow (`VALID`)
- Continuous series `evaluate_water_balance_series` active alert paused (`alert_active=True`, `detection_status=INSUFFICIENT_EVIDENCE`, `estimated_unexplained_flow_lpm=None`), resumed on return of leak, cleared cleanly after `release_persistence_windows`, and prolonged telemetry loss policies (`clear_to_stale` vs `hold_indefinitely`).

### Verified Execution Output
- **Physics Unit & Regression Suite:**  
  `python -m pytest tests/test_flow_calibration.py tests/test_water_level_filtering.py tests/test_sensor_quality.py tests/test_water_balance.py tests/test_physics_regression.py -v`  
  **Result:** **`43 passed, 0 failed`**, `1` warning (`PytestRemovedIn10Warning`), `2.30s`.
- **Complete Project Suite (`9` test files):**  
  `python -m pytest -v`  
  **Result:** **`67 passed, 0 failed`**, `6,399` warnings (`1` `PytestRemovedIn10Warning` from `anyio`, `6,398` NumPy 2.5 `joblib` unpickling `DeprecationWarning`s), `110.70s` (`0:01:50`).
