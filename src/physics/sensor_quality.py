"""Sensor health assessment, continuous fault tracking, and equipment-anomaly checks.

Quality statuses:
- VALID
- SUSPECT
- INVALID
- INSUFFICIENT_DATA

Detection statuses:
- NORMAL
- POSSIBLE_UNEXPLAINED_LOSS
- EQUIPMENT_ANOMALY
- INSUFFICIENT_EVIDENCE
- SENSOR_FAULT

INA219 current/voltage provides independent evidence of pump electrical state
(ON/OFF/TRANSITION/UNKNOWN) and cross-checks ZJ-S201 flow readings; it never replaces
the flow meter. Sensor faults and equipment anomalies never trigger extraction alerts.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np
import pandas as pd

from src.physics.calibration import _is_finite_number


class QualityStatus(str, Enum):
    VALID = "VALID"
    SUSPECT = "SUSPECT"
    INVALID = "INVALID"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class PumpState(str, Enum):
    ON = "ON"
    OFF = "OFF"
    TRANSITION = "TRANSITION"
    UNKNOWN = "UNKNOWN"


class RefillState(str, Enum):
    NO_REFILL = "NO_REFILL"
    MEASURED_REFILL = "MEASURED_REFILL"
    UNMEASURED_REFILL = "UNMEASURED_REFILL"
    TRANSITION = "TRANSITION"
    UNKNOWN = "UNKNOWN"


class DetectionStatus(str, Enum):
    NORMAL = "NORMAL"
    POSSIBLE_UNEXPLAINED_LOSS = "POSSIBLE_UNEXPLAINED_LOSS"
    EQUIPMENT_ANOMALY = "EQUIPMENT_ANOMALY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    SENSOR_FAULT = "SENSOR_FAULT"


@dataclass(frozen=True)
class SensorQualityConfig:
    """Thresholds and rules for hardware sensor-quality and equipment verification.

    Default bounds are uncalibrated engineering placeholders requiring empirical verification
    against physical container hardware before production deployment.
    """

    min_valid_level_samples: int = 3
    frozen_min_samples: int = 10
    frozen_min_duration_s: float = 0.0
    frozen_tolerance_cm: float = 0.0
    max_single_step_jump_cm: float | None = None
    max_plausible_rate_cm_per_s: float | None = 5.0
    step_noise_allowance_cm: float = 1.5
    max_invalid_level_fraction: float = 0.50
    suspect_outlier_fraction: float = 0.40
    min_window_flow_coverage: float = 0.60
    max_consecutive_missing_flow_samples: int = 1
    steady_flow_transition_tolerance_lpm: float = 0.25
    require_ina219: bool = True
    pump_on_current_threshold_a: float = 0.30
    pump_off_current_threshold_a: float = 0.10
    min_valid_current_a: float = -0.05
    max_valid_current_a: float = 15.0
    min_valid_voltage_v: float = 0.0
    max_valid_voltage_v: float = 26.0
    stall_flow_threshold_lpm: float = 0.05
    unpowered_flow_threshold_lpm: float = 0.25
    max_plausible_flow_lpm: float | None = 100.0

    def __post_init__(self) -> None:
        if self.min_valid_level_samples < 2:
            raise ValueError("min_valid_level_samples must be >= 2.")
        if self.frozen_min_samples < 2:
            raise ValueError("frozen_min_samples must be >= 2.")
        if not _is_finite_number(self.frozen_min_duration_s) or float(self.frozen_min_duration_s) < 0.0:
            raise ValueError("frozen_min_duration_s must be finite and >= 0.")
        if not _is_finite_number(self.frozen_tolerance_cm) or float(self.frozen_tolerance_cm) < 0.0:
            raise ValueError("frozen_tolerance_cm must be finite and >= 0.")
        if not _is_finite_number(self.step_noise_allowance_cm) or float(self.step_noise_allowance_cm) < 0.0:
            raise ValueError("step_noise_allowance_cm must be finite and >= 0.")
        if not _is_finite_number(self.min_window_flow_coverage) or not (0.0 < float(self.min_window_flow_coverage) <= 1.0):
            raise ValueError("min_window_flow_coverage must lie in (0, 1].")
        if self.max_consecutive_missing_flow_samples < 0:
            raise ValueError("max_consecutive_missing_flow_samples must be >= 0.")
        if (
            not _is_finite_number(self.steady_flow_transition_tolerance_lpm)
            or float(self.steady_flow_transition_tolerance_lpm) < 0.0
        ):
            raise ValueError("steady_flow_transition_tolerance_lpm must be finite and >= 0.")
        if self.pump_off_current_threshold_a > self.pump_on_current_threshold_a:
            raise ValueError("pump_off_current_threshold_a cannot exceed pump_on_current_threshold_a.")


@dataclass(frozen=True)
class SensorQualityAssessment:
    """Structured quality, pump-state, refill-state, and fault diagnostic record."""

    measurement_quality: QualityStatus
    pump_state: PumpState
    refill_state: RefillState
    flags: tuple[str, ...]
    ina219_valid: bool
    level_valid: bool
    flow_valid: bool
    refill_valid: bool
    has_equipment_mismatch: bool = False
    mismatch_type: str | None = None
    sharp_flow_transition: bool = False
    resolved_registered_flow_lpm: tuple[float | None, ...] | None = None
    resolved_registered_flow_valid: tuple[bool, ...] | None = None
    resolved_refill_flow_lpm: tuple[float | None, ...] | None = None
    resolved_refill_flow_valid: tuple[bool, ...] | None = None


def infer_pump_state(
    pump_current_a: float | None,
    pump_voltage_v: float | None,
    config: SensorQualityConfig | None = None,
) -> tuple[PumpState, bool, tuple[str, ...]]:
    """Infer pump electrical state independently from INA219 current and voltage.

    Returns ``(pump_state, ina219_readings_valid, flags)``.
    """
    cfg = config or SensorQualityConfig()
    flags: list[str] = []

    current_missing = not _is_finite_number(pump_current_a)
    voltage_missing = not _is_finite_number(pump_voltage_v)
    if current_missing or voltage_missing:
        if current_missing:
            flags.append("MISSING_INA219_CURRENT")
        if voltage_missing:
            flags.append("MISSING_INA219_VOLTAGE")
        return PumpState.UNKNOWN, False, tuple(flags)

    curr = float(pump_current_a)
    volt = float(pump_voltage_v)

    if curr < cfg.min_valid_current_a or curr > cfg.max_valid_current_a:
        flags.append("INVALID_INA219_CURRENT_RANGE")
    if volt < cfg.min_valid_voltage_v or volt > cfg.max_valid_voltage_v:
        flags.append("INVALID_INA219_VOLTAGE_RANGE")

    if flags:
        return PumpState.UNKNOWN, False, tuple(flags)

    if curr >= cfg.pump_on_current_threshold_a:
        return PumpState.ON, True, ()
    if curr <= cfg.pump_off_current_threshold_a:
        return PumpState.OFF, True, ()

    return PumpState.UNKNOWN, True, ("AMBIGUOUS_PUMP_CURRENT_DEADBAND",)


def detect_frozen_runs(
    timestamps_elapsed_s: Sequence[float] | np.ndarray,
    raw_heights_cm: Sequence[float | None] | np.ndarray,
    config: SensorQualityConfig | None = None,
) -> np.ndarray:
    """Detect frozen ultrasonic sensor sequences across a continuous series.

    Resets tracking cleanly on missing/non-finite readings and whenever valid level
    changes exceed ``frozen_tolerance_cm``. Triggers only when both
    ``count >= frozen_min_samples`` and ``elapsed_duration >= frozen_min_duration_s``.
    """
    cfg = config or SensorQualityConfig()
    t_arr = np.asarray(timestamps_elapsed_s, dtype=float)
    h_arr = np.asarray(pd.to_numeric(pd.Series(raw_heights_cm, dtype="float64"), errors="coerce"), dtype=float)
    if len(t_arr) != len(h_arr):
        raise ValueError("timestamps_elapsed_s and raw_heights_cm must have equal length.")

    frozen_mask = np.zeros(len(h_arr), dtype=bool)
    run: deque[tuple[float, float]] = deque()

    for idx in range(len(h_arr)):
        t_val = t_arr[idx]
        h_val = h_arr[idx]
        if not math.isfinite(t_val) or not math.isfinite(h_val):
            run.clear()
            continue

        run.append((float(t_val), float(h_val)))
        while len(run) > 1:
            vals = [item[1] for item in run]
            if (max(vals) - min(vals)) <= float(cfg.frozen_tolerance_cm):
                break
            run.popleft()

        if len(run) >= cfg.frozen_min_samples:
            duration_s = run[-1][0] - run[0][0]
            if duration_s >= float(cfg.frozen_min_duration_s):
                frozen_mask[idx] = True

    return frozen_mask


def _check_frozen_readings(
    timestamps_elapsed_s: np.ndarray,
    values: np.ndarray,
    cfg: SensorQualityConfig,
) -> bool:
    """Return True if the terminal state of a window ends inside a frozen sequence."""
    if len(values) == 0:
        return False
    mask = detect_frozen_runs(timestamps_elapsed_s, values, cfg)
    return bool(mask[-1])


def _check_implausible_jumps(
    timestamps_elapsed_s: np.ndarray,
    raw_heights_cm: np.ndarray,
    cfg: SensorQualityConfig,
    water_level_sigma_cm: float | None = None,
) -> bool:
    """Return True if adjacent valid samples violate time-aware physical plausibility bounds."""
    valid_idx = np.flatnonzero(np.isfinite(raw_heights_cm) & np.isfinite(timestamps_elapsed_s))
    if len(valid_idx) < 2:
        return False

    t_valid = timestamps_elapsed_s[valid_idx]
    h_valid = raw_heights_cm[valid_idx]
    dh = np.abs(np.diff(h_valid))
    dt = np.diff(t_valid)

    sigma_allowance = (
        3.5 * math.sqrt(2.0) * float(water_level_sigma_cm)
        if water_level_sigma_cm is not None and math.isfinite(float(water_level_sigma_cm))
        else 0.0
    )
    noise_allowance = max(float(cfg.step_noise_allowance_cm), sigma_allowance)

    if cfg.max_single_step_jump_cm is not None and np.any(dh > float(cfg.max_single_step_jump_cm)):
        return True

    for delta_h, delta_t in zip(dh, dt):
        if delta_t <= 0.0:
            if delta_h > noise_allowance:
                return True
        elif cfg.max_plausible_rate_cm_per_s is not None:
            allowed_change = float(cfg.max_plausible_rate_cm_per_s) * float(delta_t) + noise_allowance
            if delta_h > allowed_change:
                return True

    return False


def _as_aligned_list(value: object, target_len: int) -> list[object]:
    """Broadcast a scalar across target_len or validate a sequence of matching length."""
    if isinstance(value, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        seq = list(value)
        if len(seq) != target_len:
            raise ValueError(f"Sequence telemetry length ({len(seq)}) must match level window length ({target_len}).")
        return seq
    return [value] * target_len


def _evaluate_flow_interval_coverage(
    *,
    flow_vals: Sequence[object],
    flow_ok_list: Sequence[bool],
    flow_err_list: Sequence[object],
    point_pump_states: Sequence[PumpState] | None,
    integration_mode: str,
    cfg: SensorQualityConfig,
    label_prefix: str = "REGISTERED_FLOW",
) -> tuple[bool, bool, bool, list[float | None], list[bool], list[str], bool]:
    """Validate interval-level flow completeness, transitions, and steady gap rules.

    Returns ``(flow_valid, any_invalid, insufficient, resolved_vals, resolved_mask, flags, sharp_transition)``.
    Never substitutes missing flow with zero and never stretches readings across missing intervals
    that border pump/flow transitions or consecutive dropouts.
    """
    n = len(flow_vals)
    missing_reasons = {
        "MISSING_REGISTERED_FLOW",
        "MISSING_OR_NONFINITE_FLOW",
        "MISSING_OR_NONFINITE_FREQUENCY",
    }
    raw_nums: list[float | None] = [None] * n
    raw_valid: list[bool] = [False] * n
    any_invalid = False
    flags: list[str] = []

    for idx, (q_val, q_ok, q_err) in enumerate(zip(flow_vals, flow_ok_list, flow_err_list)):
        if not q_ok:
            if q_err in missing_reasons or (q_val is None and q_err is None):
                continue
            any_invalid = True
        elif not _is_finite_number(q_val):
            continue
        else:
            q_num = float(q_val)
            if q_num < 0.0 or (cfg.max_plausible_flow_lpm is not None and q_num > float(cfg.max_plausible_flow_lpm)):
                any_invalid = True
            else:
                raw_nums[idx] = q_num
                raw_valid[idx] = True

    if any_invalid:
        flags.append(f"INVALID_{label_prefix}")
        return False, True, False, raw_nums, raw_valid, flags, False

    valid_pts = sum(raw_valid)
    if valid_pts == 0:
        flags.append(f"MISSING_{label_prefix}")
        return False, False, True, raw_nums, raw_valid, flags, False

    # Check sharp flow step changes across valid samples
    valid_only = [raw_nums[i] for i in range(n) if raw_valid[i] and raw_nums[i] is not None]
    sharp_flow_step = any(
        abs(valid_only[i + 1] - valid_only[i]) > float(cfg.steady_flow_transition_tolerance_lpm)
        for i in range(len(valid_only) - 1)
    )

    if n == 1:
        return True, False, False, raw_nums, raw_valid, flags, False

    # Consecutive missing check
    max_missing_run = 0
    cur_run = 0
    for ok in raw_valid:
        if ok:
            cur_run = 0
        else:
            cur_run += 1
            if cur_run > max_missing_run:
                max_missing_run = cur_run

    if max_missing_run > cfg.max_consecutive_missing_flow_samples:
        flags.append(f"MISSING_CONSECUTIVE_{label_prefix}_SAMPLES")
        return False, False, True, raw_nums, raw_valid, flags, sharp_flow_step

    # Boundary & interior steady gap validation
    resolved_vals = list(raw_nums)
    resolved_mask = list(raw_valid)
    insufficient = False

    for idx in range(n):
        if raw_valid[idx]:
            continue

        if idx == n - 1:
            # Terminal subinterval has no future sample to validate continuation
            flags.append(f"MISSING_{label_prefix}_AT_WINDOW_BOUNDARY")
            insufficient = True
            continue

        if idx == 0:
            # Under interval_step, subinterval (0, 1] uses idx=1; under trapezoidal, boundary idx=0 is required.
            if integration_mode == "trapezoidal":
                flags.append(f"MISSING_{label_prefix}_AT_WINDOW_BOUNDARY")
                insufficient = True
                continue
            # Check pump stability across (0, 1] in interval_step before tolerating missing q[0]
            if point_pump_states is not None:
                p0, p1 = point_pump_states[0], point_pump_states[1]
                if p0 != p1 or p0 in {PumpState.UNKNOWN, PumpState.TRANSITION}:
                    flags.append(f"MISSING_{label_prefix}_AT_TRANSITION_BOUNDARY")
                    insufficient = True
                    continue
            # Borrow q[1] purely for array completeness in step mode; all subintervals use q[1..]
            resolved_vals[0] = raw_nums[1]
            resolved_mask[0] = raw_valid[1]
            continue

        # Interior single gap 0 < idx < n - 1 (neighbors idx-1 and idx+1 are valid because max_missing_run <= 1)
        prev_q = raw_nums[idx - 1]
        next_q = raw_nums[idx + 1]
        if prev_q is None or next_q is None:
            flags.append(f"MISSING_{label_prefix}")
            insufficient = True
            continue

        if abs(next_q - prev_q) > float(cfg.steady_flow_transition_tolerance_lpm):
            flags.append(f"MISSING_{label_prefix}_DURING_TRANSITION")
            insufficient = True
            continue

        if point_pump_states is not None:
            p_win = {point_pump_states[idx - 1], point_pump_states[idx], point_pump_states[idx + 1]}
            if len(p_win) > 1 or PumpState.UNKNOWN in p_win or PumpState.TRANSITION in p_win:
                flags.append(f"MISSING_{label_prefix}_DURING_TRANSITION")
                insufficient = True
                continue

        # Safe steady interior bridge: midpoint keeps grid spacing accurate without step stretching
        resolved_vals[idx] = 0.5 * (prev_q + next_q)
        resolved_mask[idx] = True

    raw_coverage = valid_pts / n
    if raw_coverage < float(cfg.min_window_flow_coverage):
        flags.append(f"INSUFFICIENT_{label_prefix}_COVERAGE")
        insufficient = True

    if insufficient:
        return False, False, True, raw_nums, raw_valid, flags, sharp_flow_step

    if valid_pts < n:
        flags.append(f"PARTIAL_MISSING_{label_prefix}")

    return True, False, False, resolved_vals, resolved_mask, flags, sharp_flow_step


def assess_sensor_quality(
    *,
    timestamps_elapsed_s: Sequence[float] | np.ndarray,
    raw_height_cm: Sequence[float | None] | np.ndarray,
    filtered_height_cm: Sequence[float | None] | np.ndarray,
    outlier_mask: Sequence[bool] | np.ndarray,
    conversion_reasons: Sequence[str],
    rate_is_valid: bool,
    rate_failure_reason: str | None = None,
    registered_flow_lpm: float | Sequence[float | None] | None = None,
    registered_flow_is_valid: bool | Sequence[bool] = True,
    registered_flow_error_reason: str | Sequence[str | None] | None = None,
    refill_state: RefillState | str | Sequence[RefillState | str] = RefillState.UNKNOWN,
    refill_flow_lpm: float | Sequence[float | None] | None = None,
    pump_current_a: float | Sequence[float | None] | None = None,
    pump_voltage_v: float | Sequence[float | None] | None = None,
    assume_zero_refill_when_unknown: bool = False,
    external_frozen_detected: bool | None = None,
    water_level_sigma_cm: float | None = None,
    refill_transition_detected: bool = False,
    flow_integration_mode: str = "interval_step",
    allow_trapezoidal_across_transitions: bool = True,
    config: SensorQualityConfig | None = None,
) -> SensorQualityAssessment:
    """Assess end-to-end sensor health and equipment consistency over an observation window."""
    cfg = config or SensorQualityConfig()
    flags: list[str] = []
    invalid_detected = False
    insufficient_detected = False
    suspect_detected = False

    t_arr = np.asarray(timestamps_elapsed_s, dtype=float)
    raw_arr = np.asarray(pd.to_numeric(pd.Series(raw_height_cm, dtype="float64"), errors="coerce"), dtype=float)
    filt_arr = np.asarray(pd.to_numeric(pd.Series(filtered_height_cm, dtype="float64"), errors="coerce"), dtype=float)
    out_arr = np.asarray(outlier_mask, dtype=bool)
    n_total = len(raw_arr)

    bad_geom_set = {
        "DISTANCE_BELOW_MIN_VALID_RANGE",
        "DISTANCE_ABOVE_MAX_VALID_RANGE",
        "IMPOSSIBLE_WATER_HEIGHT",
    }
    geometry_bad = sum(1 for r in conversion_reasons if r in bad_geom_set)
    missing_level = sum(1 for r in conversion_reasons if r == "MISSING_OR_NONFINITE_DISTANCE")
    valid_filt_count = int(np.isfinite(filt_arr).sum())

    if n_total == 0:
        insufficient_detected = True
        flags.append("EMPTY_LEVEL_WINDOW")
    else:
        # Outlier-memory fix: only fail healthy windows if the *current* reading is invalid
        # or if >= max_invalid_level_fraction of the window failed physical geometry bounds.
        if geometry_bad > 0:
            latest_bad = conversion_reasons[-1] in bad_geom_set
            if latest_bad or (geometry_bad / n_total) >= cfg.max_invalid_level_fraction:
                flags.append("GEOMETRY_OUT_OF_RANGE_LEVEL")
                invalid_detected = True
            else:
                flags.append("HISTORICAL_BAD_LEVEL_SKIPPED")

        if missing_level > 0:
            flags.append("MISSING_LEVEL_OBSERVATIONS")

        frozen_hit = (
            bool(external_frozen_detected)
            if external_frozen_detected is not None
            else _check_frozen_readings(t_arr, raw_arr, cfg)
        )
        if frozen_hit:
            flags.append("FROZEN_ULTRASONIC_READINGS")
            invalid_detected = True

        clean_for_jump = np.where(~out_arr, raw_arr, np.nan)
        if _check_implausible_jumps(t_arr, clean_for_jump, cfg, water_level_sigma_cm=water_level_sigma_cm):
            flags.append("IMPLAUSIBLE_LEVEL_CHANGE")
            invalid_detected = True

        outlier_count = int(out_arr.sum())
        if outlier_count > 0:
            flags.append("ULTRASONIC_OUTLIERS_REJECTED")
            if (outlier_count / max(1, int(np.isfinite(raw_arr).sum()))) > cfg.suspect_outlier_fraction:
                suspect_detected = True

    if valid_filt_count < cfg.min_valid_level_samples or not rate_is_valid:
        flags.append(rate_failure_reason or "INSUFFICIENT_VALID_LEVEL_SAMPLES")
        insufficient_detected = True

    # Point-wise INA219 pump-state evaluation across window (needed for flow interval transition checks)
    target_n = max(1, n_total)
    curr_list = _as_aligned_list(pump_current_a, target_n)
    volt_list = _as_aligned_list(pump_voltage_v, target_n)
    point_pump_states: list[PumpState] = []
    point_ina_ok: list[bool] = []
    any_ina_invalid = False
    any_ina_missing = False
    any_ina_deadband = False

    for c_val, v_val in zip(curr_list, volt_list):
        p_st, p_ok, p_flags = infer_pump_state(
            None if c_val is None else float(c_val) if _is_finite_number(c_val) else c_val,
            None if v_val is None else float(v_val) if _is_finite_number(v_val) else v_val,
            cfg,
        )
        point_pump_states.append(p_st)
        point_ina_ok.append(p_ok)
        for pf in p_flags:
            flags.append(pf)
            if pf.startswith("INVALID_INA219"):
                any_ina_invalid = True
            elif pf.startswith("MISSING_INA219"):
                any_ina_missing = True
            elif pf == "AMBIGUOUS_PUMP_CURRENT_DEADBAND":
                any_ina_deadband = True

    if any_ina_invalid:
        invalid_detected = True
    elif any_ina_missing:
        if cfg.require_ina219:
            insufficient_detected = True
        else:
            suspect_detected = True
    elif any_ina_deadband:
        suspect_detected = True

    valid_pump_states = [st for st, ok in zip(point_pump_states, point_ina_ok) if ok]
    if not valid_pump_states or any_ina_invalid or (cfg.require_ina219 and any_ina_missing):
        overall_pump_state = PumpState.UNKNOWN
    else:
        distinct_on_off = {st for st in valid_pump_states if st in {PumpState.ON, PumpState.OFF}}
        if len(distinct_on_off) > 1:
            overall_pump_state = PumpState.TRANSITION
        elif distinct_on_off == {PumpState.ON}:
            overall_pump_state = PumpState.ON
        elif distinct_on_off == {PumpState.OFF}:
            overall_pump_state = PumpState.OFF
        else:
            overall_pump_state = PumpState.UNKNOWN

    ina_ok = (not any_ina_invalid) and (not any_ina_missing)

    # Point-wise & interval-level registered flow health assessment
    flow_vals = _as_aligned_list(registered_flow_lpm, target_n)
    flow_ok_list = [bool(x) for x in _as_aligned_list(registered_flow_is_valid, target_n)]
    flow_err_list = _as_aligned_list(registered_flow_error_reason, target_n)

    (
        flow_valid,
        any_flow_invalid,
        flow_insufficient,
        resolved_flow_vals,
        point_flow_valid,
        flow_flags,
        sharp_flow_step,
    ) = _evaluate_flow_interval_coverage(
        flow_vals=flow_vals,
        flow_ok_list=flow_ok_list,
        flow_err_list=flow_err_list,
        point_pump_states=point_pump_states,
        integration_mode=flow_integration_mode,
        cfg=cfg,
        label_prefix="REGISTERED_FLOW",
    )
    flags.extend(flow_flags)
    if any_flow_invalid:
        invalid_detected = True
    if flow_insufficient:
        insufficient_detected = True

    # Guard trapezoidal integration across sharp discontinuous transitions unless explicitly permitted
    sharp_transition = sharp_flow_step or (overall_pump_state == PumpState.TRANSITION)
    if (
        flow_integration_mode == "trapezoidal"
        and sharp_transition
        and not allow_trapezoidal_across_transitions
    ):
        flags.append("UNSAFE_TRAPEZOIDAL_ACROSS_TRANSITION")
        insufficient_detected = True
        flow_valid = False

    # Point-by-point cross-check of INA219 pump state vs aligned ZJ-S201 flow
    on_zero_count = 0
    off_nonzero_count = 0
    compared_pairs = 0
    for p_st, p_ok, q_val, q_ok in zip(point_pump_states, point_ina_ok, resolved_flow_vals, point_flow_valid):
        if p_ok and q_ok and q_val is not None:
            q_num = float(q_val)
            compared_pairs += 1
            if p_st == PumpState.ON and q_num <= cfg.stall_flow_threshold_lpm:
                on_zero_count += 1
            elif p_st == PumpState.OFF and q_num >= cfg.unpowered_flow_threshold_lpm:
                off_nonzero_count += 1

    has_equipment_mismatch = False
    mismatch_type: str | None = None
    if compared_pairs > 0:
        if on_zero_count > 0 and on_zero_count >= max(1, math.ceil(0.5 * compared_pairs)):
            flags.append("PUMP_ON_ZERO_FLOW_MISMATCH")
            suspect_detected = True
            has_equipment_mismatch = True
            mismatch_type = "PUMP_ON_ZERO_FLOW_MISMATCH"
        elif off_nonzero_count > 0 and off_nonzero_count >= max(1, math.ceil(0.5 * compared_pairs)):
            flags.append("PUMP_OFF_NONZERO_FLOW_MISMATCH")
            suspect_detected = True
            has_equipment_mismatch = True
            mismatch_type = "PUMP_OFF_NONZERO_FLOW_MISMATCH"

    # Point-wise & interval-level refill state and transition detection across window
    ref_state_list = _as_aligned_list(refill_state, target_n)
    ref_flow_list = _as_aligned_list(refill_flow_lpm, target_n)
    parsed_refill_list: list[RefillState] = []
    for raw_rs in ref_state_list:
        try:
            parsed_refill_list.append(RefillState(raw_rs))
        except ValueError:
            parsed_refill_list.append(RefillState.UNKNOWN)

    ref_resolved_vals: list[float | None] = [None] * target_n
    ref_resolved_mask: list[bool] = [False] * target_n

    distinct_refills = set(parsed_refill_list)
    transition_in_window = refill_transition_detected or (len(distinct_refills) > 1)
    if transition_in_window:
        parsed_refill = RefillState.TRANSITION
        flags.append("REFILL_STATE_TRANSITION_IN_WINDOW")
        insufficient_detected = True
        refill_valid = False
    else:
        parsed_refill = parsed_refill_list[0]
        refill_valid = False
        if parsed_refill == RefillState.NO_REFILL:
            bad_nonzero = any(
                rf is not None and _is_finite_number(rf) and abs(float(rf)) > 1e-9 for rf in ref_flow_list
            )
            if bad_nonzero:
                flags.append("NONZERO_FLOW_WITH_NO_REFILL_STATE")
                invalid_detected = True
            else:
                refill_valid = True
                ref_resolved_vals = [0.0] * target_n
                ref_resolved_mask = [True] * target_n
        elif parsed_refill == RefillState.MEASURED_REFILL:
            ref_ok_raw = [_is_finite_number(rf) and float(rf) >= 0.0 for rf in ref_flow_list]
            ref_err_raw = [
                ("INVALID_REFILL_FLOW_RANGE" if (_is_finite_number(rf) and float(rf) < 0.0) else None)
                for rf in ref_flow_list
            ]
            (
                ref_ok_iv,
                ref_inv,
                ref_ins,
                ref_resolved_vals,
                ref_resolved_mask,
                ref_flags,
                sharp_ref_step,
            ) = _evaluate_flow_interval_coverage(
                flow_vals=ref_flow_list,
                flow_ok_list=ref_ok_raw,
                flow_err_list=ref_err_raw,
                point_pump_states=None,
                integration_mode=flow_integration_mode,
                cfg=cfg,
                label_prefix="MEASURED_REFILL_FLOW",
            )
            flags.extend(ref_flags)
            if ref_inv:
                invalid_detected = True
            elif ref_ins:
                insufficient_detected = True
            else:
                refill_valid = ref_ok_iv
                if (
                    flow_integration_mode == "trapezoidal"
                    and sharp_ref_step
                    and not allow_trapezoidal_across_transitions
                ):
                    flags.append("UNSAFE_TRAPEZOIDAL_ACROSS_REFILL_TRANSITION")
                    insufficient_detected = True
                    refill_valid = False
        elif parsed_refill in {RefillState.UNMEASURED_REFILL, RefillState.UNKNOWN}:
            if assume_zero_refill_when_unknown and parsed_refill == RefillState.UNKNOWN:
                flags.append("ASSUMED_ZERO_REFILL_WHEN_UNKNOWN")
                suspect_detected = True
                refill_valid = True
            else:
                flags.append(f"REFILL_STATE_{parsed_refill.value}")
                insufficient_detected = True

    # Precedence: INVALID > INSUFFICIENT_DATA > SUSPECT > VALID
    if invalid_detected:
        overall = QualityStatus.INVALID
    elif insufficient_detected:
        overall = QualityStatus.INSUFFICIENT_DATA
    elif suspect_detected:
        overall = QualityStatus.SUSPECT
    else:
        overall = QualityStatus.VALID

    return SensorQualityAssessment(
        measurement_quality=overall,
        pump_state=overall_pump_state,
        refill_state=parsed_refill,
        flags=tuple(dict.fromkeys(flags)),
        ina219_valid=ina_ok,
        level_valid=(not invalid_detected and valid_filt_count >= cfg.min_valid_level_samples and rate_is_valid),
        flow_valid=flow_valid,
        refill_valid=refill_valid,
        has_equipment_mismatch=has_equipment_mismatch,
        mismatch_type=mismatch_type,
        sharp_flow_transition=sharp_transition,
        resolved_registered_flow_lpm=tuple(resolved_flow_vals),
        resolved_registered_flow_valid=tuple(point_flow_valid),
        resolved_refill_flow_lpm=tuple(ref_resolved_vals),
        resolved_refill_flow_valid=tuple(ref_resolved_mask),
    )
