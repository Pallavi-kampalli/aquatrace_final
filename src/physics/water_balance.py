"""Physics-based water-balance estimator with temporal alignment and hysteresis.

Core governing equations:
    Q_unexplained = Q_in - Q_registered - dV/dt

Where:
    h_cm = sensor_reference_height_cm - measured_distance_cm   (upward positive)
    V(h) = integral from 0 to h of A(u) du                     (volume-height integral)
    dV/dt = OLS_slope_over_elapsed_time(V(h_i), t_i) * 60      (L/min)

Interval alignment for series telemetry:
    Flow rate series Q(t_k) are integrated over identical elapsed intervals (dt_k) into
    cumulative flow volume U(t_k) and differentiated with the exact same timestamp-aware
    OLS slope operator as V(t_k), eliminating transient startup/shutdown distortion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from src.physics.calibration import (
    CM3_PER_LITRE,
    CM3_PER_S_TO_LPM,
    SECONDS_PER_MINUTE,
    ContainerGeometry,
    FlowMeterCalibration,
    UncertaintyConfig,
    _is_finite_number,
    convert_distance_series_to_height_cm,
)
from src.physics.filtering import (
    LevelFilterConfig,
    _parse_timestamps_to_elapsed_s,
    estimate_level_rate_window,
    estimate_ols_slope_window,
    filter_water_level_series,
)
from src.physics.sensor_quality import (
    DetectionStatus,
    PumpState,
    QualityStatus,
    RefillState,
    SensorQualityConfig,
    assess_sensor_quality,
    detect_frozen_runs,
)


@dataclass(frozen=True)
class WaterBalanceConfig:
    """Configurable thresholds, hysteresis, and safety options for water-balance detection.

    NOTE: Default thresholds below are UNCALIBRATED engineering placeholders.
    Operators should benchmark empirical noise and use ``recommended_production()``
    with bench-calibrated parameters before live alerting.

    Attributes:
        loss_threshold_lpm: Alert entry threshold (UNCALIBRATED default = 0.25 L/min).
        uncertainty_sigma_multiplier: Statistical multiplier on propagated uncertainty.
        negative_residual_tolerance_lpm: Deadband below zero before labeling ``NEGATIVE_RESIDUAL``.
        min_persistence_windows: Consecutive exceeding windows required to enter alert.
        release_threshold_lpm: Optional explicit lower hysteresis exit threshold (L/min).
            If None, computed as ``release_threshold_fraction * effective_alert_threshold``.
        release_threshold_fraction: Ratio in (0, 1] used when ``release_threshold_lpm`` is None.
        release_persistence_windows: Consecutive below-release windows required to clear alert.
        mismatch_persistence_windows: Consecutive pump-flow mismatch windows required before
            emitting ``EQUIPMENT_ANOMALY`` (debounces transient startup/flow jitter).
        flow_integration_mode: ``"interval_step"`` (backward-held pulse-window rate per interval)
            or ``"trapezoidal"`` (linear interpolation between adjacent timestamps).
        assume_zero_refill_when_unknown: Must remain False unless explicitly overridden.
        treat_suspect_as_insufficient: If True, non-mismatch ``SUSPECT`` states return
            ``INSUFFICIENT_EVIDENCE``.
        treat_mismatch_as_equipment_anomaly: If True, persistent pump-vs-flow mismatches emit
            ``EQUIPMENT_ANOMALY`` rather than ``INSUFFICIENT_EVIDENCE`` or ``SENSOR_FAULT``.
        require_uncertainty_for_alert: If True, withhold alerts when uncertainty is None.
    """

    loss_threshold_lpm: float = 0.25
    uncertainty_sigma_multiplier: float = 2.0
    negative_residual_tolerance_lpm: float = 0.0
    min_persistence_windows: int = 1
    release_threshold_lpm: float | None = None
    release_threshold_fraction: float = 0.60
    release_persistence_windows: int = 2
    mismatch_persistence_windows: int = 2
    flow_integration_mode: Literal["interval_step", "trapezoidal"] = "interval_step"
    allow_trapezoidal_across_transitions: bool = False
    max_insufficient_hold_windows: int | None = 5
    prolonged_loss_behavior: Literal["clear_to_stale", "hold_indefinitely"] = "clear_to_stale"
    assume_zero_refill_when_unknown: bool = False
    treat_suspect_as_insufficient: bool = True
    treat_mismatch_as_equipment_anomaly: bool = True
    require_uncertainty_for_alert: bool = False

    def __post_init__(self) -> None:
        if not _is_finite_number(self.loss_threshold_lpm) or float(self.loss_threshold_lpm) < 0.0:
            raise ValueError("loss_threshold_lpm must be finite and >= 0.")
        if (
            not _is_finite_number(self.uncertainty_sigma_multiplier)
            or float(self.uncertainty_sigma_multiplier) < 0.0
        ):
            raise ValueError("uncertainty_sigma_multiplier must be finite and >= 0.")
        if (
            not _is_finite_number(self.negative_residual_tolerance_lpm)
            or float(self.negative_residual_tolerance_lpm) < 0.0
        ):
            raise ValueError("negative_residual_tolerance_lpm must be finite and >= 0.")
        if self.min_persistence_windows < 1:
            raise ValueError("min_persistence_windows must be >= 1.")
        if self.release_threshold_lpm is not None:
            if not _is_finite_number(self.release_threshold_lpm) or float(self.release_threshold_lpm) < 0.0:
                raise ValueError("release_threshold_lpm must be finite and >= 0 when provided.")
        if not _is_finite_number(self.release_threshold_fraction) or not (
            0.0 < float(self.release_threshold_fraction) <= 1.0
        ):
            raise ValueError("release_threshold_fraction must lie in (0, 1].")
        if self.release_persistence_windows < 1:
            raise ValueError("release_persistence_windows must be >= 1.")
        if self.mismatch_persistence_windows < 1:
            raise ValueError("mismatch_persistence_windows must be >= 1.")
        if self.max_insufficient_hold_windows is not None and self.max_insufficient_hold_windows < 1:
            raise ValueError("max_insufficient_hold_windows must be >= 1 when provided.")
        if self.prolonged_loss_behavior not in {"clear_to_stale", "hold_indefinitely"}:
            raise ValueError("prolonged_loss_behavior must be 'clear_to_stale' or 'hold_indefinitely'.")
        if self.flow_integration_mode not in {"interval_step", "trapezoidal"}:
            raise ValueError("flow_integration_mode must be 'interval_step' or 'trapezoidal'.")

    @classmethod
    def recommended_production(
        cls,
        *,
        loss_threshold_lpm: float = 0.25,
        release_threshold_lpm: float | None = None,
        release_threshold_fraction: float = 0.60,
        min_persistence_windows: int = 3,
        release_persistence_windows: int = 2,
        mismatch_persistence_windows: int = 2,
        max_insufficient_hold_windows: int | None = 5,
        prolonged_loss_behavior: Literal["clear_to_stale", "hold_indefinitely"] = "clear_to_stale",
        require_uncertainty_for_alert: bool = True,
    ) -> WaterBalanceConfig:
        """Recommended noise-hardened hysteresis configuration for continuous monitoring.

        Default numeric values remain UNCALIBRATED placeholders until verified by
        benchtop container and sensor uncertainty tests.
        """
        return cls(
            loss_threshold_lpm=loss_threshold_lpm,
            release_threshold_lpm=release_threshold_lpm,
            release_threshold_fraction=release_threshold_fraction,
            min_persistence_windows=min_persistence_windows,
            release_persistence_windows=release_persistence_windows,
            mismatch_persistence_windows=mismatch_persistence_windows,
            max_insufficient_hold_windows=max_insufficient_hold_windows,
            prolonged_loss_behavior=prolonged_loss_behavior,
            require_uncertainty_for_alert=require_uncertainty_for_alert,
        )


@dataclass(frozen=True)
class WaterBalanceResult:
    """Structured output from a water-balance evaluation window."""

    # Required interpretation & status outputs
    estimated_unexplained_flow_lpm: float | None
    residual_uncertainty_lpm: float | None
    measurement_quality: QualityStatus
    pump_state: str
    refill_state: str
    persistence_status: str
    detection_status: DetectionStatus

    # Individual physical input terms returned alongside the residual
    refill_flow_lpm: float | None
    registered_flow_lpm: float | None
    container_area_cm2: float | None
    container_area_m2: float | None
    dh_dt_cm_per_s: float | None
    dh_dt_m_per_s: float | None
    storage_change_rate_lpm: float | None
    latest_height_cm: float | None

    # Diagnostics, hysteresis & metadata
    valid_level_samples: int
    time_span_s: float
    consecutive_exceedances: int
    quality_flags: tuple[str, ...]
    uncertainty_available: bool
    interpretation_note: str
    consecutive_below_release: int = 0
    alert_active: bool = False
    consecutive_mismatches: int = 0
    consecutive_insufficient_windows: int = 0


def compute_residual_uncertainty_lpm(
    *,
    area_cm2: float,
    dh_dt_cm_per_s: float,
    refill_state: RefillState,
    uncertainty_config: UncertaintyConfig | None,
    propagated_rate_sigma_cm_per_s: float | None = None,
) -> float | None:
    """Propagate documented 1-sigma component uncertainties into Q_unexplained (L/min).

    Never invents missing sensor accuracy values: returns ``None`` if any active
    component uncertainty has not been explicitly configured.
    """
    if uncertainty_config is None:
        return None

    rate_sigma = (
        uncertainty_config.water_level_rate_sigma_cm_per_s
        if uncertainty_config.water_level_rate_sigma_cm_per_s is not None
        else propagated_rate_sigma_cm_per_s
    )
    if rate_sigma is None:
        return None
    if uncertainty_config.container_area_sigma_cm2 is None:
        return None
    if uncertainty_config.registered_flow_sigma_lpm is None:
        return None

    if refill_state == RefillState.MEASURED_REFILL:
        if uncertainty_config.refill_flow_sigma_lpm is None:
            return None
        sigma_q_in = float(uncertainty_config.refill_flow_sigma_lpm)
    elif refill_state == RefillState.NO_REFILL:
        sigma_q_in = (
            float(uncertainty_config.refill_flow_sigma_lpm)
            if uncertainty_config.refill_flow_sigma_lpm is not None
            else 0.0
        )
    else:
        return None

    sigma_q_reg = float(uncertainty_config.registered_flow_sigma_lpm)
    sigma_area = float(uncertainty_config.container_area_sigma_cm2)
    sigma_dh_dt = float(rate_sigma)

    term_area_rate = CM3_PER_S_TO_LPM * float(area_cm2) * sigma_dh_dt
    term_rate_area = CM3_PER_S_TO_LPM * float(dh_dt_cm_per_s) * sigma_area

    variance = sigma_q_in**2 + sigma_q_reg**2 + term_area_rate**2 + term_rate_area**2
    return float(math.sqrt(variance))


def _resolve_flow_point_series(
    *,
    registered_flow_lpm: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    registered_pulse_frequency_hz: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    flow_calibration: FlowMeterCalibration | None,
    target_len: int,
) -> tuple[list[float | None], list[bool], list[str | None], bool]:
    """Resolve scalar or sequence registered flow into aligned per-sample lists."""
    if registered_pulse_frequency_hz is not None:
        if flow_calibration is None:
            raise ValueError("flow_calibration is required when registered_pulse_frequency_hz is provided.")
        if isinstance(registered_pulse_frequency_hz, (list, tuple, np.ndarray, pd.Series, pd.Index)):
            seq = list(registered_pulse_frequency_hz)
            if len(seq) != target_len:
                raise ValueError("registered_pulse_frequency_hz length must match timestamps length.")
            is_seq = True
        else:
            seq = [registered_pulse_frequency_hz] * target_len
            is_seq = False

        flows: list[float | None] = []
        valids: list[bool] = []
        reasons: list[str | None] = []
        for f_val in seq:
            cal = flow_calibration.frequency_hz_to_flow_lpm(f_val)
            flows.append(cal.flow_lpm)
            valids.append(cal.is_valid)
            reasons.append(None if cal.is_valid else cal.reason)
        return flows, valids, reasons, is_seq

    if isinstance(registered_flow_lpm, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        seq_q = list(registered_flow_lpm)
        if len(seq_q) != target_len:
            raise ValueError("registered_flow_lpm length must match timestamps length.")
        is_seq = True
    else:
        seq_q = [registered_flow_lpm] * target_len
        is_seq = False

    flows = []
    valids = []
    reasons = []
    for q_val in seq_q:
        if not _is_finite_number(q_val):
            flows.append(None)
            valids.append(False)
            reasons.append("MISSING_REGISTERED_FLOW")
        else:
            v = float(q_val)
            if v < 0.0:
                flows.append(v)
                valids.append(False)
                reasons.append("NEGATIVE_REGISTERED_FLOW")
            else:
                flows.append(v)
                valids.append(True)
                reasons.append(None)
    return flows, valids, reasons, is_seq


def _aggregate_interval_flow_lpm(
    *,
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    elapsed_s: np.ndarray,
    flow_series: Sequence[float | None],
    valid_mask: Sequence[bool],
    integration_mode: Literal["interval_step", "trapezoidal"],
    filter_config: LevelFilterConfig,
) -> float | None:
    """Integrate flow series over elapsed time and compute matching OLS dU/dt in L/min.

    Using the exact same timestamp-aware OLS slope operator on cumulative flow U(t)
    as on storage V(t) preserves linear mass conservation across pump transitions and
    irregular sampling intervals without replacing missing samples with zero.
    """
    pts = [
        (float(t), float(q))
        for t, q, ok in zip(elapsed_s, flow_series, valid_mask)
        if ok and q is not None and math.isfinite(float(q)) and math.isfinite(float(t))
    ]
    if not pts:
        return None
    if len(pts) == 1:
        return pts[0][1]

    t_vals = np.array([p[0] for p in pts], dtype=float)
    q_vals = np.array([p[1] for p in pts], dtype=float)
    if float(t_vals[-1] - t_vals[0]) <= 0.0:
        return float(np.mean(q_vals))

    # Fast exact identity check: constant flow integrates cleanly to itself
    if np.allclose(q_vals, q_vals[0], atol=1e-12, rtol=0.0):
        return float(q_vals[0])

    # Build cumulative volume U(t) in litres using matched elapsed dt
    u_litres = np.zeros(len(t_vals), dtype=float)
    dt_s = np.diff(t_vals)
    if integration_mode == "interval_step":
        u_litres[1:] = np.cumsum(q_vals[1:] * dt_s / SECONDS_PER_MINUTE)
    else:
        u_litres[1:] = np.cumsum(0.5 * (q_vals[:-1] + q_vals[1:]) * dt_s / SECONDS_PER_MINUTE)

    # Differentiate U(t) on the valid point grid using OLS slope -> L/s * 60 = L/min
    ts_arr = pd.DatetimeIndex(timestamps)
    valid_indices = [
        idx
        for idx, (t, q, ok) in enumerate(zip(elapsed_s, flow_series, valid_mask))
        if ok and q is not None and math.isfinite(float(q)) and math.isfinite(float(t))
    ]
    ts_sub = ts_arr[valid_indices]

    if len(ts_sub) >= filter_config.rate_window_min_samples:
        slope_l_per_s, _, _, _, ok_ols, _ = estimate_ols_slope_window(
            timestamps=ts_sub,
            values=u_litres,
            config=LevelFilterConfig(
                rolling_median_window=filter_config.rolling_median_window,
                min_median_samples=filter_config.min_median_samples,
                outlier_method="none",
                rate_window_min_samples=2,
                min_rate_time_span_s=1e-9,
                max_rate_sample_gap_s=filter_config.max_rate_sample_gap_s,
            ),
        )
        if ok_ols and slope_l_per_s is not None:
            return float(slope_l_per_s * SECONDS_PER_MINUTE)

    # Fallback when fewer valid points than OLS min_samples: exact elapsed-time mean
    return float((u_litres[-1] * SECONDS_PER_MINUTE) / (t_vals[-1] - t_vals[0]))


def _compute_storage_and_area(
    *,
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    filtered_height_cm: np.ndarray,
    geometry: ContainerGeometry,
    filter_config: LevelFilterConfig,
    dh_dt_cm_per_s: float | None,
) -> tuple[float | None, float | None, float | None, float | None, bool, str | None]:
    """Compute (storage_rate_lpm, area_cm2, area_m2, latest_height_cm, ok, reason).

    For variable-area geometry, converts each valid filtered height into contained volume
    V(h_i) = integral A(h) dh (in litres) and takes OLS dV/dt * 60 in L/min so tapered or
    irregular tanks conserve volume exactly over the entire derivative interval.
    """
    valid_mask = np.isfinite(filtered_height_cm)
    valid_heights = filtered_height_cm[valid_mask]
    latest_height_cm = float(valid_heights[-1]) if len(valid_heights) > 0 else None

    if not geometry.is_variable_area:
        area_cm2 = geometry.area_at_height_cm2(latest_height_cm)
        area_m2 = geometry.area_at_height_m2(latest_height_cm)
        if dh_dt_cm_per_s is None:
            return None, area_cm2, area_m2, latest_height_cm, False, "NO_LEVEL_RATE"
        storage_lpm = CM3_PER_S_TO_LPM * area_cm2 * dh_dt_cm_per_s
        return storage_lpm, area_cm2, area_m2, latest_height_cm, True, None

    if latest_height_cm is None or len(valid_heights) == 0:
        return None, None, None, None, False, "INSUFFICIENT_VALID_LEVEL_SAMPLES"

    mean_height_cm = float(np.mean(valid_heights))
    area_cm2 = geometry.area_at_height_cm2(mean_height_cm)
    area_m2 = area_cm2 / 10_000.0

    volumes_l = np.full(len(filtered_height_cm), np.nan, dtype=float)
    for idx, h_val in enumerate(filtered_height_cm):
        if math.isfinite(h_val):
            volumes_l[idx] = geometry.volume_at_height_litres(float(h_val))

    dv_dt_l_per_s, _, _, _, ok_vol, vol_reason = estimate_ols_slope_window(
        timestamps=timestamps,
        values=volumes_l,
        config=filter_config,
    )
    if not ok_vol or dv_dt_l_per_s is None:
        return None, area_cm2, area_m2, latest_height_cm, False, vol_reason

    return float(dv_dt_l_per_s * SECONDS_PER_MINUTE), area_cm2, area_m2, latest_height_cm, True, None


def _evaluate_window_core(
    *,
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    elapsed_s: np.ndarray,
    raw_height_cm: np.ndarray,
    filtered_height_cm: np.ndarray,
    outlier_mask: np.ndarray,
    conv_reasons: Sequence[str],
    external_frozen_detected: bool | None,
    geometry: ContainerGeometry,
    registered_flow_lpm: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    registered_pulse_frequency_hz: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    flow_calibration: FlowMeterCalibration | None,
    refill_state: RefillState | str | Sequence[RefillState | str],
    refill_flow_lpm: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    pump_current_a: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    pump_voltage_v: float | Sequence[float | None] | pd.Series | np.ndarray | None,
    flt_cfg: LevelFilterConfig,
    qual_cfg: SensorQualityConfig,
    wb_cfg: WaterBalanceConfig,
    uncertainty_config: UncertaintyConfig | None,
    prior_exceedances: int,
    prior_below_release: int,
    alert_currently_active: bool,
    prior_mismatches: int,
    prior_insufficient: int = 0,
) -> WaterBalanceResult:
    """Core window evaluator operating on pre-filtered causal heights and window telemetry."""
    n = len(elapsed_s)
    level_sigma_cm = uncertainty_config.water_level_sigma_cm if uncertainty_config is not None else None
    rate_est = estimate_level_rate_window(
        timestamps=timestamps,
        filtered_height_cm=filtered_height_cm,
        config=flt_cfg,
        water_level_sigma_cm=level_sigma_cm,
    )

    flow_series, flow_valid_list, flow_err_list, _ = _resolve_flow_point_series(
        registered_flow_lpm=registered_flow_lpm,
        registered_pulse_frequency_hz=registered_pulse_frequency_hz,
        flow_calibration=flow_calibration,
        target_len=n,
    )

    quality = assess_sensor_quality(
        timestamps_elapsed_s=elapsed_s,
        raw_height_cm=raw_height_cm,
        filtered_height_cm=filtered_height_cm,
        outlier_mask=outlier_mask,
        conversion_reasons=conv_reasons,
        rate_is_valid=rate_est.is_valid,
        rate_failure_reason=None if rate_est.is_valid else rate_est.reason,
        registered_flow_lpm=flow_series,
        registered_flow_is_valid=flow_valid_list,
        registered_flow_error_reason=flow_err_list,
        refill_state=refill_state,
        refill_flow_lpm=refill_flow_lpm,
        pump_current_a=pump_current_a,
        pump_voltage_v=pump_voltage_v,
        assume_zero_refill_when_unknown=wb_cfg.assume_zero_refill_when_unknown,
        external_frozen_detected=external_frozen_detected,
        water_level_sigma_cm=level_sigma_cm,
        flow_integration_mode=wb_cfg.flow_integration_mode,
        allow_trapezoidal_across_transitions=wb_cfg.allow_trapezoidal_across_transitions,
        config=qual_cfg,
    )

    extra_flags = list(quality.flags)
    # Only surface point-level calibration rejection codes when flow health failed or was invalid
    if not quality.flow_valid:
        for r in flow_err_list:
            if r is not None and not r.startswith("MISSING") and r not in extra_flags:
                extra_flags.append(r)

    # Determine aligned time-weighted registered flow and refill flow over exact window
    valid_level_idx = np.flatnonzero(np.isfinite(filtered_height_cm))
    if len(valid_level_idx) >= 2:
        span_slice = slice(int(valid_level_idx[0]), int(valid_level_idx[-1]) + 1)
    else:
        span_slice = slice(0, n)

    resolved_reg = (
        list(quality.resolved_registered_flow_lpm)
        if quality.resolved_registered_flow_lpm is not None
        else flow_series
    )
    resolved_reg_ok = (
        list(quality.resolved_registered_flow_valid)
        if quality.resolved_registered_flow_valid is not None
        else flow_valid_list
    )

    q_reg_lpm: float | None = None
    if quality.flow_valid:
        q_reg_lpm = _aggregate_interval_flow_lpm(
            timestamps=pd.DatetimeIndex(timestamps)[span_slice],
            elapsed_s=elapsed_s[span_slice],
            flow_series=resolved_reg[span_slice],
            valid_mask=resolved_reg_ok[span_slice],
            integration_mode=wb_cfg.flow_integration_mode,
            filter_config=flt_cfg,
        )

    q_in_lpm: float | None = None
    if quality.refill_state == RefillState.NO_REFILL and quality.refill_valid:
        q_in_lpm = 0.0
    elif quality.refill_state == RefillState.MEASURED_REFILL and quality.refill_valid:
        raw_ref_seq = (
            list(refill_flow_lpm)
            if isinstance(refill_flow_lpm, (list, tuple, np.ndarray, pd.Series, pd.Index))
            else [refill_flow_lpm] * n
        )
        resolved_ref = (
            list(quality.resolved_refill_flow_lpm)
            if quality.resolved_refill_flow_lpm is not None
            else [None if not _is_finite_number(x) else float(x) for x in raw_ref_seq]
        )
        resolved_ref_ok = (
            list(quality.resolved_refill_flow_valid)
            if quality.resolved_refill_flow_valid is not None
            else [x is not None and float(x) >= 0.0 for x in resolved_ref]
        )
        q_in_lpm = _aggregate_interval_flow_lpm(
            timestamps=pd.DatetimeIndex(timestamps)[span_slice],
            elapsed_s=elapsed_s[span_slice],
            flow_series=resolved_ref[span_slice],
            valid_mask=resolved_ref_ok[span_slice],
            integration_mode=wb_cfg.flow_integration_mode,
            filter_config=flt_cfg,
        )
    elif quality.refill_state == RefillState.UNKNOWN and wb_cfg.assume_zero_refill_when_unknown:
        q_in_lpm = 0.0

    # Storage rate (exact constant area or integrated V(h) volume slope)
    storage_rate_lpm, area_cm2, area_m2, latest_height_cm, storage_ok, storage_reason = (
        _compute_storage_and_area(
            timestamps=timestamps,
            filtered_height_cm=filtered_height_cm,
            geometry=geometry,
            filter_config=flt_cfg,
            dh_dt_cm_per_s=rate_est.dh_dt_cm_per_s,
        )
    )
    if storage_reason is not None and storage_reason not in extra_flags:
        extra_flags.append(storage_reason)

    q_unexplained: float | None = None
    residual_sigma: float | None = None
    can_compute_numerics = (
        rate_est.is_valid
        and rate_est.dh_dt_cm_per_s is not None
        and storage_ok
        and storage_rate_lpm is not None
        and area_cm2 is not None
        and q_reg_lpm is not None
        and quality.flow_valid
        and q_in_lpm is not None
        and quality.measurement_quality != QualityStatus.INVALID
    )
    if can_compute_numerics:
        assert rate_est.dh_dt_cm_per_s is not None
        assert area_cm2 is not None
        assert q_reg_lpm is not None
        assert q_in_lpm is not None
        assert storage_rate_lpm is not None
        q_unexplained = q_in_lpm - q_reg_lpm - storage_rate_lpm
        residual_sigma = compute_residual_uncertainty_lpm(
            area_cm2=area_cm2,
            dh_dt_cm_per_s=rate_est.dh_dt_cm_per_s,
            refill_state=quality.refill_state,
            uncertainty_config=uncertainty_config,
            propagated_rate_sigma_cm_per_s=rate_est.propagated_rate_sigma_cm_per_s,
        )

    # Fault, Equipment Anomaly, Insufficiency, and Hysteresis State Machine
    consecutive_ex = 0
    consecutive_rel = 0
    consecutive_mismatches = 0
    consecutive_insuff = 0
    alert_active = False
    persistence_status = "UNAVAILABLE"

    def _pause_on_insufficient(note_text: str) -> tuple[DetectionStatus, bool, int, int, int, str, str]:
        ins_count = prior_insufficient + 1
        if alert_currently_active:
            exceeded_prolonged = (
                wb_cfg.prolonged_loss_behavior == "clear_to_stale"
                and wb_cfg.max_insufficient_hold_windows is not None
                and ins_count >= wb_cfg.max_insufficient_hold_windows
            )
            if exceeded_prolonged:
                return (
                    DetectionStatus.INSUFFICIENT_EVIDENCE,
                    False,
                    0,
                    0,
                    ins_count,
                    "PROLONGED_TELEMETRY_LOSS_CLEARED",
                    "Prolonged telemetry insufficiency exceeded hold limit; stale active alert cleared.",
                )
            return (
                DetectionStatus.INSUFFICIENT_EVIDENCE,
                True,
                prior_exceedances,
                prior_below_release,
                ins_count,
                "ALERT_PAUSED_INSUFFICIENT_DATA",
                "Current window is INSUFFICIENT_EVIDENCE; prior active alert preserved without counting gaps.",
            )
        return (
            DetectionStatus.INSUFFICIENT_EVIDENCE,
            False,
            0,
            0,
            ins_count,
            "UNAVAILABLE",
            note_text,
        )

    if quality.measurement_quality == QualityStatus.INVALID:
        detection_status = DetectionStatus.SENSOR_FAULT
        note = "Sensor fault or physically invalid reading; water balance withheld and fault clears active latch."
    elif quality.measurement_quality == QualityStatus.INSUFFICIENT_DATA:
        (
            detection_status,
            alert_active,
            consecutive_ex,
            consecutive_rel,
            consecutive_insuff,
            persistence_status,
            note,
        ) = _pause_on_insufficient("Insufficient valid data, unstable refill state, or missing measurements.")
    elif quality.has_equipment_mismatch and wb_cfg.treat_mismatch_as_equipment_anomaly:
        consecutive_mismatches = prior_mismatches + 1
        if consecutive_mismatches >= wb_cfg.mismatch_persistence_windows:
            detection_status = DetectionStatus.EQUIPMENT_ANOMALY
            persistence_status = "PERSISTENT_EQUIPMENT_MISMATCH"
            if quality.mismatch_type == "PUMP_ON_ZERO_FLOW_MISMATCH":
                note = (
                    "Pump current active with zero registered flow; inspect for dry running, "
                    "blocked intake/pipe, pump malfunction, or stalled flow impeller."
                )
            else:
                note = (
                    "Pump appears electrically OFF while registered flow is nonzero; inspect for "
                    "gravity siphoning, delayed coast-down flow, flow noise, or pump-state threshold."
                )
        else:
            (
                detection_status,
                alert_active,
                consecutive_ex,
                consecutive_rel,
                consecutive_insuff,
                _,
                _,
            ) = _pause_on_insufficient("Transient pump-vs-flow mismatch below debounce persistence.")
            persistence_status = "TRANSIENT_EQUIPMENT_MISMATCH"
            note = "Transient pump-vs-flow mismatch below debounce persistence; awaiting confirmation."
    elif q_unexplained is None or (quality.measurement_quality == QualityStatus.SUSPECT and wb_cfg.treat_suspect_as_insufficient):
        (
            detection_status,
            alert_active,
            consecutive_ex,
            consecutive_rel,
            consecutive_insuff,
            persistence_status,
            note,
        ) = _pause_on_insufficient("Suspect sensor state or incomplete inputs; residual withheld until health clears.")
    elif wb_cfg.require_uncertainty_for_alert and residual_sigma is None:
        (
            detection_status,
            alert_active,
            consecutive_ex,
            consecutive_rel,
            consecutive_insuff,
            persistence_status,
            note,
        ) = _pause_on_insufficient("Empirical uncertainty configuration required before issuing unexplained-loss alerts.")
    else:
        enter_threshold = float(wb_cfg.loss_threshold_lpm)
        if residual_sigma is not None:
            enter_threshold = max(
                enter_threshold,
                float(wb_cfg.uncertainty_sigma_multiplier) * float(residual_sigma),
            )
        exit_threshold = (
            min(enter_threshold, float(wb_cfg.release_threshold_lpm))
            if wb_cfg.release_threshold_lpm is not None
            else float(wb_cfg.release_threshold_fraction) * enter_threshold
        )

        if not alert_currently_active:
            if q_unexplained < -float(wb_cfg.negative_residual_tolerance_lpm):
                persistence_status = "NEGATIVE_RESIDUAL"
                detection_status = DetectionStatus.NORMAL
                note = (
                    "Negative residual (apparent gain or meter over-registration); preserved unclipped "
                    "and not classified as water loss."
                )
            elif q_unexplained >= enter_threshold:
                consecutive_ex = prior_exceedances + 1
                if consecutive_ex >= wb_cfg.min_persistence_windows:
                    alert_active = True
                    persistence_status = "PERSISTENT_EXCEEDANCE"
                    detection_status = DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS
                    note = "Persistent positive water-balance residual exceeds threshold; physical check advised."
                else:
                    alert_active = False
                    persistence_status = "TRANSIENT_EXCEEDANCE"
                    detection_status = DetectionStatus.NORMAL
                    note = "Transient positive residual below persistence requirement."
            else:
                persistence_status = "NOT_EXCEEDED"
                detection_status = DetectionStatus.NORMAL
                note = "Water balance consistent with registered and refill flows within threshold."
        else:
            # Active alert hysteresis state: stay latched in [exit_threshold, inf) or until release count met
            if q_unexplained >= exit_threshold:
                alert_active = True
                consecutive_rel = 0
                consecutive_ex = (prior_exceedances + 1) if q_unexplained >= enter_threshold else prior_exceedances
                persistence_status = (
                    "PERSISTENT_EXCEEDANCE" if q_unexplained >= enter_threshold else "HYSTERESIS_HOLD"
                )
                detection_status = DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS
                note = (
                    "Unexplained loss alert remains active within hysteresis hold band."
                    if persistence_status == "HYSTERESIS_HOLD"
                    else "Persistent positive water-balance residual exceeds threshold; physical check advised."
                )
            else:
                consecutive_rel = prior_below_release + 1
                if consecutive_rel >= wb_cfg.release_persistence_windows:
                    alert_active = False
                    consecutive_ex = 0
                    persistence_status = (
                        "NEGATIVE_RESIDUAL"
                        if q_unexplained < -float(wb_cfg.negative_residual_tolerance_lpm)
                        else "HYSTERESIS_RELEASED"
                    )
                    detection_status = DetectionStatus.NORMAL
                    note = "Residual stayed below hysteresis release threshold for required duration; alert cleared."
                else:
                    alert_active = True
                    consecutive_ex = prior_exceedances
                    persistence_status = "HYSTERESIS_RELEASE_PENDING"
                    detection_status = DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS
                    note = "Residual dropped below release threshold; holding alert until release persistence met."

    return WaterBalanceResult(
        estimated_unexplained_flow_lpm=q_unexplained,
        residual_uncertainty_lpm=residual_sigma,
        measurement_quality=quality.measurement_quality,
        pump_state=quality.pump_state.value,
        refill_state=quality.refill_state.value,
        persistence_status=persistence_status,
        detection_status=detection_status,
        refill_flow_lpm=q_in_lpm,
        registered_flow_lpm=q_reg_lpm,
        container_area_cm2=area_cm2,
        container_area_m2=area_m2,
        dh_dt_cm_per_s=rate_est.dh_dt_cm_per_s,
        dh_dt_m_per_s=rate_est.dh_dt_m_per_s,
        storage_change_rate_lpm=storage_rate_lpm,
        latest_height_cm=latest_height_cm,
        valid_level_samples=rate_est.valid_sample_count,
        time_span_s=rate_est.time_span_s,
        consecutive_exceedances=consecutive_ex,
        quality_flags=tuple(dict.fromkeys(extra_flags)),
        uncertainty_available=(residual_sigma is not None),
        interpretation_note=note,
        consecutive_below_release=consecutive_rel,
        alert_active=alert_active,
        consecutive_mismatches=consecutive_mismatches,
        consecutive_insufficient_windows=consecutive_insuff,
    )


def estimate_water_balance(
    *,
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    measured_distance_cm: Sequence[float | None] | pd.Series | np.ndarray,
    geometry: ContainerGeometry,
    registered_flow_lpm: float | Sequence[float | None] | pd.Series | np.ndarray | None = None,
    registered_pulse_frequency_hz: float | Sequence[float | None] | pd.Series | np.ndarray | None = None,
    flow_calibration: FlowMeterCalibration | None = None,
    refill_state: RefillState | str | Sequence[RefillState | str] = RefillState.UNKNOWN,
    refill_flow_lpm: float | Sequence[float | None] | pd.Series | np.ndarray | None = None,
    pump_current_a: float | Sequence[float | None] | pd.Series | np.ndarray | None = None,
    pump_voltage_v: float | Sequence[float | None] | pd.Series | np.ndarray | None = None,
    filter_config: LevelFilterConfig | None = None,
    quality_config: SensorQualityConfig | None = None,
    water_balance_config: WaterBalanceConfig | None = None,
    uncertainty_config: UncertaintyConfig | None = None,
    prior_exceedances: int = 0,
    prior_below_release: int = 0,
    alert_currently_active: bool = False,
    prior_mismatches: int = 0,
    prior_insufficient: int = 0,
) -> WaterBalanceResult:
    """Estimate unexplained water loss over a timestamped window.

    Accepts either scalar or window-length sequences for registered flow, refill flow,
    refill state, and INA219 electrical telemetry.
    """
    wb_cfg = water_balance_config or WaterBalanceConfig()
    flt_cfg = filter_config or LevelFilterConfig()
    qual_cfg = quality_config or SensorQualityConfig()

    heights_cm, conv_reasons = convert_distance_series_to_height_cm(measured_distance_cm, geometry)
    filtered_df = filter_water_level_series(timestamps, heights_cm, flt_cfg)

    return _evaluate_window_core(
        timestamps=filtered_df["timestamp"],
        elapsed_s=filtered_df["elapsed_s"].to_numpy(dtype=float),
        raw_height_cm=filtered_df["raw_height_cm"].to_numpy(dtype=float),
        filtered_height_cm=filtered_df["filtered_height_cm"].to_numpy(dtype=float),
        outlier_mask=filtered_df["is_outlier"].to_numpy(dtype=bool),
        conv_reasons=conv_reasons.tolist(),
        external_frozen_detected=None,
        geometry=geometry,
        registered_flow_lpm=registered_flow_lpm,
        registered_pulse_frequency_hz=registered_pulse_frequency_hz,
        flow_calibration=flow_calibration,
        refill_state=refill_state,
        refill_flow_lpm=refill_flow_lpm,
        pump_current_a=pump_current_a,
        pump_voltage_v=pump_voltage_v,
        flt_cfg=flt_cfg,
        qual_cfg=qual_cfg,
        wb_cfg=wb_cfg,
        uncertainty_config=uncertainty_config,
        prior_exceedances=prior_exceedances,
        prior_below_release=prior_below_release,
        alert_currently_active=alert_currently_active,
        prior_mismatches=prior_mismatches,
        prior_insufficient=prior_insufficient,
    )


def evaluate_water_balance_series(
    df: pd.DataFrame,
    *,
    geometry: ContainerGeometry,
    flow_calibration: FlowMeterCalibration | None = None,
    window_size: int = 5,
    filter_config: LevelFilterConfig | None = None,
    quality_config: SensorQualityConfig | None = None,
    water_balance_config: WaterBalanceConfig | None = None,
    uncertainty_config: UncertaintyConfig | None = None,
) -> pd.DataFrame:
    """Evaluate water balance sequentially with continuous causal filtering and temporal alignment.

    Fixes audit defects by:
    1. Converting and causally filtering water heights across the entire continuous
       series ONCE so rejected outliers never re-enter OLS as windows slide.
    2. Tracking frozen HC-SR04 sequences across the continuous series independently of
       ``window_size``.
    3. Passing window-aligned sequences of registered flow, refill flow, refill state,
       and INA219 telemetry to integrate Q_reg and Q_in over the exact same interval as dV/dt.
    4. Propagating persistence, release hysteresis, and equipment mismatch debounce states.
    """
    if window_size < 2:
        raise ValueError("window_size must be >= 2.")
    required_cols = {"timestamp", "measured_distance_cm"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required telemetry columns: {sorted(missing)}")

    wb_cfg = water_balance_config or WaterBalanceConfig()
    flt_cfg = filter_config or LevelFilterConfig()
    qual_cfg = quality_config or SensorQualityConfig()

    work = df.sort_values("timestamp").reset_index(drop=True)
    _, _ = _parse_timestamps_to_elapsed_s(work["timestamp"])

    heights_cm, conv_reasons = convert_distance_series_to_height_cm(work["measured_distance_cm"], geometry)
    filtered_full = filter_water_level_series(work["timestamp"], heights_cm, flt_cfg)

    elapsed_all = filtered_full["elapsed_s"].to_numpy(dtype=float)
    raw_all = filtered_full["raw_height_cm"].to_numpy(dtype=float)
    filt_all = filtered_full["filtered_height_cm"].to_numpy(dtype=float)
    out_all = filtered_full["is_outlier"].to_numpy(dtype=bool)
    reasons_all = conv_reasons.tolist()
    ts_all = filtered_full["timestamp"]

    frozen_series_mask = detect_frozen_runs(elapsed_all, raw_all, qual_cfg)

    has_q_reg = "registered_flow_lpm" in work.columns
    has_freq = "registered_pulse_frequency_hz" in work.columns
    has_ref_state = "refill_state" in work.columns
    has_ref_flow = "refill_flow_lpm" in work.columns
    has_curr = "pump_current_a" in work.columns
    has_volt = "pump_voltage_v" in work.columns

    records: list[dict[str, object]] = []
    prior_exceedances = 0
    prior_below_release = 0
    alert_active = False
    prior_mismatches = 0
    prior_insufficient = 0

    for idx in range(len(work)):
        start = max(0, idx - window_size + 1)
        sl = slice(start, idx + 1)

        q_reg_win = (
            [None if pd.isna(x) else float(x) for x in work["registered_flow_lpm"].iloc[sl]]
            if has_q_reg
            else None
        )
        freq_win = (
            [None if pd.isna(x) else float(x) for x in work["registered_pulse_frequency_hz"].iloc[sl]]
            if has_freq
            else None
        )
        ref_state_win = (
            [RefillState.UNKNOWN if pd.isna(x) else x for x in work["refill_state"].iloc[sl]]
            if has_ref_state
            else RefillState.UNKNOWN
        )
        ref_flow_win = (
            [None if pd.isna(x) else float(x) for x in work["refill_flow_lpm"].iloc[sl]]
            if has_ref_flow
            else None
        )
        curr_win = (
            [None if pd.isna(x) else float(x) for x in work["pump_current_a"].iloc[sl]]
            if has_curr
            else None
        )
        volt_win = (
            [None if pd.isna(x) else float(x) for x in work["pump_voltage_v"].iloc[sl]]
            if has_volt
            else None
        )

        res = _evaluate_window_core(
            timestamps=ts_all.iloc[sl],
            elapsed_s=elapsed_all[sl],
            raw_height_cm=raw_all[sl],
            filtered_height_cm=filt_all[sl],
            outlier_mask=out_all[sl],
            conv_reasons=reasons_all[sl],
            external_frozen_detected=bool(frozen_series_mask[idx]),
            geometry=geometry,
            registered_flow_lpm=q_reg_win,
            registered_pulse_frequency_hz=freq_win,
            flow_calibration=flow_calibration,
            refill_state=ref_state_win,
            refill_flow_lpm=ref_flow_win,
            pump_current_a=curr_win,
            pump_voltage_v=volt_win,
            flt_cfg=flt_cfg,
            qual_cfg=qual_cfg,
            wb_cfg=wb_cfg,
            uncertainty_config=uncertainty_config,
            prior_exceedances=prior_exceedances,
            prior_below_release=prior_below_release,
            alert_currently_active=alert_active,
            prior_mismatches=prior_mismatches,
            prior_insufficient=prior_insufficient,
        )

        prior_exceedances = res.consecutive_exceedances
        prior_below_release = res.consecutive_below_release
        alert_active = res.alert_active
        prior_mismatches = res.consecutive_mismatches
        prior_insufficient = res.consecutive_insufficient_windows

        records.append(
            {
                "timestamp": work.loc[idx, "timestamp"],
                "estimated_unexplained_flow_lpm": res.estimated_unexplained_flow_lpm,
                "residual_uncertainty_lpm": res.residual_uncertainty_lpm,
                "measurement_quality": res.measurement_quality.value,
                "pump_state": res.pump_state,
                "refill_state": res.refill_state,
                "persistence_status": res.persistence_status,
                "detection_status": res.detection_status.value,
                "refill_flow_lpm": res.refill_flow_lpm,
                "registered_flow_lpm": res.registered_flow_lpm,
                "container_area_cm2": res.container_area_cm2,
                "dh_dt_cm_per_s": res.dh_dt_cm_per_s,
                "storage_change_rate_lpm": res.storage_change_rate_lpm,
                "latest_height_cm": res.latest_height_cm,
                "valid_level_samples": res.valid_level_samples,
                "time_span_s": res.time_span_s,
                "alert_active": res.alert_active,
                "consecutive_exceedances": res.consecutive_exceedances,
                "consecutive_below_release": res.consecutive_below_release,
                "consecutive_mismatches": res.consecutive_mismatches,
                "consecutive_insufficient_windows": res.consecutive_insufficient_windows,
                "quality_flags": "|".join(res.quality_flags),
            }
        )

    return pd.DataFrame(records)
