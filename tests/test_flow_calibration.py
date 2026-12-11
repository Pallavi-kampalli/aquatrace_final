"""Deterministic unit tests for ZJ-S201 flow calibration and unit conversions."""

from __future__ import annotations

import math

import pytest

from src.physics.calibration import (
    ContainerGeometry,
    FlowMeterCalibration,
    convert_distance_series_to_height_cm,
    distance_cm_to_height_cm,
    pulses_to_frequency_hz,
)


def test_flow_calibration_formula_with_explicit_pulses_per_litre() -> None:
    """Verify flow_lpm = pulse_frequency_hz * 60 / pulses_per_litre for empirical factors."""
    cal_a = FlowMeterCalibration(pulses_per_litre=450.0, max_valid_frequency_hz=200.0)
    res_a = cal_a.frequency_hz_to_flow_lpm(15.0)
    assert res_a.is_valid is True
    assert res_a.flow_lpm == pytest.approx(2.0, abs=1e-12)

    cal_b = FlowMeterCalibration(pulses_per_litre=600.0, max_valid_frequency_hz=200.0)
    res_b = cal_b.frequency_hz_to_flow_lpm(15.0)
    assert res_b.is_valid is True
    assert res_b.flow_lpm == pytest.approx(1.5, abs=1e-12)


def test_flow_calibration_requires_positive_pulses_per_litre() -> None:
    """Do not allow zero, negative, or missing empirical pulses_per_litre."""
    with pytest.raises(TypeError):
        FlowMeterCalibration()  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        FlowMeterCalibration(pulses_per_litre=0.0)
    with pytest.raises(ValueError):
        FlowMeterCalibration(pulses_per_litre=-450.0)
    with pytest.raises(ValueError):
        FlowMeterCalibration(pulses_per_litre=float("nan"))


def test_flow_calibration_invalid_and_deadband_frequencies() -> None:
    """Reject negative, non-finite, and over-range frequencies; apply configured deadband."""
    cal = FlowMeterCalibration(
        pulses_per_litre=300.0,
        min_valid_frequency_hz=0.0,
        max_valid_frequency_hz=120.0,
        zero_flow_deadband_hz=0.5,
    )

    neg = cal.frequency_hz_to_flow_lpm(-2.0)
    assert neg.is_valid is False
    assert neg.flow_lpm is None
    assert neg.reason == "FREQUENCY_BELOW_MIN_VALID"

    high = cal.frequency_hz_to_flow_lpm(150.0)
    assert high.is_valid is False
    assert high.flow_lpm is None
    assert high.reason == "FREQUENCY_ABOVE_MAX_VALID"

    missing = cal.frequency_hz_to_flow_lpm(None)
    assert missing.is_valid is False
    assert missing.flow_lpm is None

    nan_res = cal.frequency_hz_to_flow_lpm(float("nan"))
    assert nan_res.is_valid is False

    deadband = cal.frequency_hz_to_flow_lpm(0.2)
    assert deadband.is_valid is True
    assert deadband.flow_lpm == 0.0

    assert pulses_to_frequency_hz(120, 4.0) == pytest.approx(30.0)
    assert pulses_to_frequency_hz(-1, 4.0) is None
    assert pulses_to_frequency_hz(10, 0.0) is None


def test_water_level_conversion_and_physical_bounds() -> None:
    """Verify h_cm = sensor_reference_height_cm - measured_distance_cm and bound rejections."""
    geom = ContainerGeometry(
        sensor_reference_height_cm=100.0,
        cross_sectional_area_cm2=2000.0,
        min_valid_distance_cm=2.0,
        max_valid_distance_cm=98.0,
    )

    ok = distance_cm_to_height_cm(40.0, geom)
    assert ok.is_valid is True
    assert ok.water_height_cm == pytest.approx(60.0)
    assert ok.water_height_m == pytest.approx(0.60)

    # Deadband & over-depth rejections (no silent substitution)
    too_close = distance_cm_to_height_cm(1.5, geom)
    assert too_close.is_valid is False and too_close.water_height_cm is None

    too_far = distance_cm_to_height_cm(105.0, geom)
    assert too_far.is_valid is False and too_far.water_height_cm is None

    missing = distance_cm_to_height_cm(None, geom)
    assert missing.is_valid is False and missing.water_height_cm is None

    heights, reasons = convert_distance_series_to_height_cm([20.0, None, 1.0, 40.0], geom)
    assert heights.iloc[0] == pytest.approx(80.0)
    assert math.isnan(heights.iloc[1]) and reasons.iloc[1] == "MISSING_OR_NONFINITE_DISTANCE"
    assert math.isnan(heights.iloc[2]) and reasons.iloc[2] == "DISTANCE_BELOW_MIN_VALID_RANGE"
    assert heights.iloc[3] == pytest.approx(60.0)
