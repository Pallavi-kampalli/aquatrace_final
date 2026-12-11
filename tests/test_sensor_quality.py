"""Deterministic unit tests for AQUATRACE sensor health and cross-sensor checks."""

from __future__ import annotations

import numpy as np

from src.physics.sensor_quality import (
    PumpState,
    QualityStatus,
    RefillState,
    SensorQualityConfig,
    assess_sensor_quality,
    infer_pump_state,
)


def test_ina219_independent_pump_state_inference() -> None:
    """Verify INA219 current & voltage classify ON, OFF, and UNKNOWN safely."""
    cfg = SensorQualityConfig(pump_on_current_threshold_a=0.3, pump_off_current_threshold_a=0.1)

    state_on, valid_on, flags_on = infer_pump_state(1.4, 12.1, cfg)
    assert state_on == PumpState.ON and valid_on is True and flags_on == ()

    state_off, valid_off, flags_off = infer_pump_state(0.02, 0.0, cfg)
    assert state_off == PumpState.OFF and valid_off is True and flags_off == ()

    state_miss, valid_miss, flags_miss = infer_pump_state(None, 12.0, cfg)
    assert state_miss == PumpState.UNKNOWN and valid_miss is False
    assert "MISSING_INA219_CURRENT" in flags_miss

    state_bad_v, valid_bad_v, flags_bad_v = infer_pump_state(1.2, -3.0, cfg)
    assert state_bad_v == PumpState.UNKNOWN and valid_bad_v is False
    assert "INVALID_INA219_VOLTAGE_RANGE" in flags_bad_v


def test_frozen_ultrasonic_readings_flagged_invalid() -> None:
    """Detect frozen bit-identical ultrasonic echo sequences as INVALID."""
    n = 10
    t = np.arange(n, dtype=float) * 5.0
    frozen_h = np.full(n, 45.0)
    res = assess_sensor_quality(
        timestamps_elapsed_s=t,
        raw_height_cm=frozen_h,
        filtered_height_cm=frozen_h,
        outlier_mask=np.zeros(n, dtype=bool),
        conversion_reasons=["OK"] * n,
        rate_is_valid=True,
        registered_flow_lpm=0.0,
        registered_flow_is_valid=True,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=12.0,
    )
    assert res.measurement_quality == QualityStatus.INVALID
    assert "FROZEN_ULTRASONIC_READINGS" in res.flags


def test_implausible_jump_and_invalid_flow_detected() -> None:
    """Flag sustained implausible level jumps and invalid flow readings as INVALID."""
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    # Jump of 40 cm between t=2s and t=4s -> 20 cm/s step change
    h = np.array([60.0, 60.0, 20.0, 20.0, 20.0])
    res_jump = assess_sensor_quality(
        timestamps_elapsed_s=t,
        raw_height_cm=h,
        filtered_height_cm=h,
        outlier_mask=np.zeros(5, dtype=bool),
        conversion_reasons=["OK"] * 5,
        rate_is_valid=True,
        registered_flow_lpm=0.0,
        registered_flow_is_valid=True,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=12.0,
    )
    assert res_jump.measurement_quality == QualityStatus.INVALID
    assert "IMPLAUSIBLE_LEVEL_CHANGE" in res_jump.flags

    # Negative registered flow error
    smooth_h = np.array([60.0, 59.8, 59.6, 59.4, 59.2])
    res_flow = assess_sensor_quality(
        timestamps_elapsed_s=t,
        raw_height_cm=smooth_h,
        filtered_height_cm=smooth_h,
        outlier_mask=np.zeros(5, dtype=bool),
        conversion_reasons=["OK"] * 5,
        rate_is_valid=True,
        registered_flow_lpm=-1.2,
        registered_flow_is_valid=False,
        registered_flow_error_reason="NEGATIVE_REGISTERED_FLOW",
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res_flow.measurement_quality == QualityStatus.INVALID
    assert "INVALID_REGISTERED_FLOW" in res_flow.flags


def test_pump_flow_cross_consistency_and_missing_ina219() -> None:
    """INA219 current cross-checks ZJ-S201 flow and flags missing electrical telemetry."""
    t = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
    h = np.array([60.0, 59.5, 59.0, 58.5, 58.0])

    # Pump current ON (1.8 A) while registered flow meter reports 0.0 L/min -> SUSPECT
    res_stall = assess_sensor_quality(
        timestamps_elapsed_s=t,
        raw_height_cm=h,
        filtered_height_cm=h,
        outlier_mask=np.zeros(5, dtype=bool),
        conversion_reasons=["OK"] * 5,
        rate_is_valid=True,
        registered_flow_lpm=0.0,
        registered_flow_is_valid=True,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.8,
        pump_voltage_v=12.0,
    )
    assert res_stall.pump_state == PumpState.ON
    assert res_stall.measurement_quality == QualityStatus.SUSPECT
    assert "PUMP_ON_ZERO_FLOW_MISMATCH" in res_stall.flags

    # Missing INA219 -> INSUFFICIENT_DATA by default
    res_missing_ina = assess_sensor_quality(
        timestamps_elapsed_s=t,
        raw_height_cm=h,
        filtered_height_cm=h,
        outlier_mask=np.zeros(5, dtype=bool),
        conversion_reasons=["OK"] * 5,
        rate_is_valid=True,
        registered_flow_lpm=1.2,
        registered_flow_is_valid=True,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=None,
        pump_voltage_v=12.0,
    )
    assert res_missing_ina.pump_state == PumpState.UNKNOWN
    assert res_missing_ina.measurement_quality == QualityStatus.INSUFFICIENT_DATA
