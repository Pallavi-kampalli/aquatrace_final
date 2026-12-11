"""Deterministic mathematical and fault-isolation tests for the water-balance engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.physics.calibration import (
    ContainerGeometry,
    FlowMeterCalibration,
    UncertaintyConfig,
)
from src.physics.filtering import LevelFilterConfig
from src.physics.sensor_quality import DetectionStatus, QualityStatus, RefillState
from src.physics.water_balance import (
    WaterBalanceConfig,
    estimate_water_balance,
    evaluate_water_balance_series,
)


def _std_geometry(area_cm2: float = 2000.0) -> ContainerGeometry:
    return ContainerGeometry(
        sensor_reference_height_cm=100.0,
        cross_sectional_area_cm2=area_cm2,
        min_valid_distance_cm=2.0,
        max_valid_distance_cm=98.0,
    )


def _std_uncertainty() -> UncertaintyConfig:
    return UncertaintyConfig(
        water_level_sigma_cm=0.1,
        container_area_sigma_cm2=20.0,
        registered_flow_sigma_lpm=0.05,
        refill_flow_sigma_lpm=0.05,
    )


def test_1_stable_water_level_no_extraction() -> None:
    """Case 1: Pump off, no refill, stable level -> Q_unexplained == 0, NORMAL."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    distances = [40.0, 40.0, 40.0, 40.0, 40.0, 40.0]

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
        uncertainty_config=_std_uncertainty(),
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.pump_state == "OFF"
    assert res.detection_status == DetectionStatus.NORMAL
    assert res.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-9)
    assert res.storage_change_rate_lpm == pytest.approx(0.0, abs=1e-9)
    assert res.latest_height_cm == pytest.approx(60.0)


def test_2_registered_extraction_only() -> None:
    """Case 2: Registered extraction of 6.0 L/min matches tank drop (-0.05 cm/s * 2000 cm^2)."""
    geom = _std_geometry(2000.0)
    flow_cal = FlowMeterCalibration(pulses_per_litre=450.0, max_valid_frequency_hz=300.0)
    # 6.0 L/min => f = 6.0 * 450 / 60 = 45.0 Hz
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    # h starts at 70 cm (distance 30 cm) and drops by 0.05 cm/s => +0.25 cm distance per 5s
    distances = [30.0 + 0.25 * i for i in range(6)]

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_pulse_frequency_hz=45.0,
        flow_calibration=flow_cal,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.6,
        pump_voltage_v=12.1,
        uncertainty_config=_std_uncertainty(),
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.pump_state == "ON"
    assert res.registered_flow_lpm == pytest.approx(6.0, abs=1e-9)
    assert res.storage_change_rate_lpm == pytest.approx(-6.0, abs=1e-9)
    assert res.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-9)
    assert res.detection_status == DetectionStatus.NORMAL


def test_3_unmonitored_extraction_with_pump_off() -> None:
    """Case 3: Pump OFF (Q_reg = 0) while level drops at -3.6 L/min -> POSSIBLE_UNEXPLAINED_LOSS."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    # -0.03 cm/s * 2000 cm^2 * 0.06 = -3.6 L/min
    distances = [30.0 + 0.15 * i for i in range(6)]

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.02,
        pump_voltage_v=0.0,
        uncertainty_config=_std_uncertainty(),
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.pump_state == "OFF"
    assert res.estimated_unexplained_flow_lpm == pytest.approx(3.6, abs=1e-9)
    assert res.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS


def test_4_simultaneous_registered_and_unmonitored_extraction() -> None:
    """Case 4: Pump extracts 4.0 L/min + manual outlet loses 2.0 L/min (total drop 6.0 L/min)."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    # Total storage drop = 6.0 L/min -> dh/dt = -0.05 cm/s -> +0.25 cm distance per 5s
    distances = [25.0 + 0.25 * i for i in range(6)]

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=4.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.4,
        pump_voltage_v=11.9,
        uncertainty_config=_std_uncertainty(),
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.pump_state == "ON"
    assert res.registered_flow_lpm == pytest.approx(4.0)
    assert res.storage_change_rate_lpm == pytest.approx(-6.0, abs=1e-9)
    assert res.estimated_unexplained_flow_lpm == pytest.approx(2.0, abs=1e-9)
    assert res.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS


def test_5_known_refill_flow_and_unknown_refill_rejection() -> None:
    """Case 5: Known Q_in = 5.0 L/min offsets tank rise + unmonitored loss; unknown Q_in rejected."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    # Tank rises at +3.6 L/min (+0.03 cm/s => distance decreases by 0.15 cm per 5s)
    # Q_in = 5.0, Q_reg = 0.0 -> Q_unexplained = 5.0 - 0.0 - 3.6 = +1.4 L/min
    distances = [60.0 - 0.15 * i for i in range(6)]

    res_known = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.MEASURED_REFILL,
        refill_flow_lpm=5.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
        uncertainty_config=_std_uncertainty(),
    )
    assert res_known.measurement_quality == QualityStatus.VALID
    assert res_known.refill_flow_lpm == pytest.approx(5.0)
    assert res_known.storage_change_rate_lpm == pytest.approx(3.6, abs=1e-9)
    assert res_known.estimated_unexplained_flow_lpm == pytest.approx(1.4, abs=1e-9)
    assert res_known.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS

    # Unknown refill must NOT silently assume Q_in = 0
    res_unknown = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.UNKNOWN,
        refill_flow_lpm=None,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_unknown.measurement_quality == QualityStatus.INSUFFICIENT_DATA
    assert res_unknown.estimated_unexplained_flow_lpm is None
    assert res_unknown.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE


def test_6_negative_residual_preserved_unclipped() -> None:
    """Case 6: Apparent gain or meter over-registration preserves negative Q_unexplained."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    # Storage change = -4.2 L/min (-0.035 cm/s), meter reads 5.0 L/min -> Q_unexplained = -0.8 L/min
    distances = [30.0 + 0.175 * i for i in range(6)]

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=5.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.estimated_unexplained_flow_lpm == pytest.approx(-0.8, abs=1e-9)
    assert res.persistence_status == "NEGATIVE_RESIDUAL"
    assert res.detection_status == DetectionStatus.NORMAL


def test_7_incorrect_container_geometry_and_variable_area_support() -> None:
    """Case 7: Invalid geometry raises ValueError; mis-calibrated area biases residual; variable A works."""
    with pytest.raises(ValueError):
        ContainerGeometry(sensor_reference_height_cm=100.0, cross_sectional_area_cm2=0.0)
    with pytest.raises(ValueError):
        ContainerGeometry(sensor_reference_height_cm=-10.0, cross_sectional_area_cm2=1000.0)
    with pytest.raises(ValueError):
        ContainerGeometry(sensor_reference_height_cm=100.0)
    with pytest.raises(ValueError):
        ContainerGeometry(
            sensor_reference_height_cm=100.0,
            cross_sectional_area_cm2=1000.0,
            min_valid_distance_cm=50.0,
            max_valid_distance_cm=30.0,
        )

    # Mis-configured area (3000 cm^2 vs true 2000 cm^2) under true 6.0 L/min registered extraction (-0.05 cm/s)
    # yields A_wrong * dh/dt = -9.0 L/min -> Q_unexplained = 0 - 6.0 - (-9.0) = +3.0 L/min bias
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    distances = [30.0 + 0.25 * i for i in range(6)]
    wrong_geom = _std_geometry(3000.0)
    res_wrong = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=wrong_geom,
        registered_flow_lpm=6.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res_wrong.estimated_unexplained_flow_lpm == pytest.approx(3.0, abs=1e-9)

    # Future variable-area geometry callback: A(h) = 1500 + 10 * h_cm
    var_geom = ContainerGeometry(
        sensor_reference_height_cm=100.0,
        area_lookup_cm2=lambda h_cm: 1500.0 + 10.0 * h_cm,
    )
    assert var_geom.area_at_height_m2(50.0) == pytest.approx(0.20)


def test_8_missing_measurements_handled_without_substitution() -> None:
    """Case 8: Missing level, missing flow, or missing INA219 never fabricated into loss alerts."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=5, freq="5s")

    # Too many missing ultrasonic samples -> INSUFFICIENT_DATA -> INSUFFICIENT_EVIDENCE
    res_miss_lvl = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[40.0, None, None, None, 41.0],
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_miss_lvl.measurement_quality == QualityStatus.INSUFFICIENT_DATA
    assert res_miss_lvl.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert res_miss_lvl.estimated_unexplained_flow_lpm is None

    # Missing flow reading -> INSUFFICIENT_DATA -> INSUFFICIENT_EVIDENCE
    res_miss_flow = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[40.0, 40.5, 41.0, 41.5, 42.0],
        geometry=geom,
        registered_flow_lpm=None,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_miss_flow.measurement_quality == QualityStatus.INSUFFICIENT_DATA
    assert res_miss_flow.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE


def test_9_and_10_noisy_ultrasonic_and_irregular_timestamps() -> None:
    """Cases 9 & 10: Outlier spike rejected & uneven timestamps yield accurate water balance."""
    geom = _std_geometry(2000.0)
    base = pd.Timestamp("2026-01-01T09:00:00+00:00")
    offsets = [0.0, 3.0, 8.0, 9.0, 14.0, 21.0, 25.0]
    ts = [base + pd.Timedelta(seconds=s) for s in offsets]
    # True level drop: -0.05 cm/s (-6.0 L/min), registered pump = 6.0 L/min, plus 1 giant spike at idx=3
    distances = [30.0 + 0.05 * s for s in offsets]
    distances[3] = 5.0  # -25 cm ultrasonic glitch spike

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=6.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
        filter_config=LevelFilterConfig(rolling_median_window=5, min_median_samples=3),
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert "ULTRASONIC_OUTLIERS_REJECTED" in res.quality_flags
    assert res.valid_level_samples == 6
    assert res.dh_dt_cm_per_s == pytest.approx(-0.05, abs=1e-9)
    assert res.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-9)
    assert res.detection_status == DetectionStatus.NORMAL


def test_11_and_12_invalid_flow_and_sensor_faults_never_alert_unexplained_loss() -> None:
    """Cases 11 & 12: Invalid flow, frozen echo, out-of-range HC-SR04, or bad INA219 -> SENSOR_FAULT."""
    geom = _std_geometry(2000.0)
    flow_cal = FlowMeterCalibration(pulses_per_litre=450.0, max_valid_frequency_hz=150.0)
    ts10 = pd.date_range("2026-01-01T09:00:00+00:00", periods=10, freq="2s")

    # 11. Invalid flow frequency (-5 Hz) during draining tank
    res_bad_flow = estimate_water_balance(
        timestamps=ts10[:6],
        measured_distance_cm=[30.0 + 0.2 * i for i in range(6)],
        geometry=geom,
        registered_pulse_frequency_hz=-5.0,
        flow_calibration=flow_cal,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.4,
        pump_voltage_v=12.0,
    )
    assert res_bad_flow.measurement_quality == QualityStatus.INVALID
    assert res_bad_flow.detection_status == DetectionStatus.SENSOR_FAULT

    # 12a. Frozen HC-SR04 sensor (10 identical readings)
    res_frozen = estimate_water_balance(
        timestamps=ts10,
        measured_distance_cm=[45.0] * 10,
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_frozen.measurement_quality == QualityStatus.INVALID
    assert res_frozen.detection_status == DetectionStatus.SENSOR_FAULT

    # 12b. Out-of-range latest ultrasonic distance (> 98 cm max)
    res_oob = estimate_water_balance(
        timestamps=ts10[:6],
        measured_distance_cm=[30.0, 30.2, 30.4, 30.6, 30.8, 120.0],
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_oob.measurement_quality == QualityStatus.INVALID
    assert res_oob.detection_status == DetectionStatus.SENSOR_FAULT

    # 12c. Invalid negative INA219 voltage
    res_bad_ina = estimate_water_balance(
        timestamps=ts10[:6],
        measured_distance_cm=[30.0 + 0.2 * i for i in range(6)],
        geometry=geom,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=-4.5,
    )
    assert res_bad_ina.measurement_quality == QualityStatus.INVALID
    assert res_bad_ina.detection_status == DetectionStatus.SENSOR_FAULT


def test_13_uncertainty_propagation_exact_and_unavailable_when_missing() -> None:
    """Case 13: Verify exact quadrature propagation and None when config is incomplete."""
    geom = _std_geometry(2000.0)
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=6, freq="5s")
    distances = [30.0 + 0.25 * i for i in range(6)]  # dh/dt = -0.05 cm/s

    unc = UncertaintyConfig(
        water_level_rate_sigma_cm_per_s=0.005,
        container_area_sigma_cm2=50.0,
        registered_flow_sigma_lpm=0.10,
        refill_flow_sigma_lpm=0.10,
    )
    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=4.0,
        refill_state=RefillState.MEASURED_REFILL,
        refill_flow_lpm=1.0,
        pump_current_a=1.4,
        pump_voltage_v=12.0,
        uncertainty_config=unc,
    )
    expected_sigma = math.sqrt(
        0.10**2
        + 0.10**2
        + (0.06 * 2000.0 * 0.005) ** 2
        + (0.06 * (-0.05) * 50.0) ** 2
    )
    assert res.uncertainty_available is True
    assert res.residual_uncertainty_lpm == pytest.approx(expected_sigma, abs=1e-12)

    # Without uncertainty config -> must NOT invent accuracy
    res_no_unc = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom,
        registered_flow_lpm=4.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.4,
        pump_voltage_v=12.0,
        uncertainty_config=None,
    )
    assert res_no_unc.uncertainty_available is False
    assert res_no_unc.residual_uncertainty_lpm is None


def test_14_unit_conversions_and_multiwindow_persistence() -> None:
    """Case 14: Verify cm->m, cm^2->m^2, and persistence gating across sequential windows."""
    geom = _std_geometry(1000.0)  # 1000 cm^2 == 0.1 m^2
    ts = pd.date_range("2026-01-01T09:00:00+00:00", periods=8, freq="5s")
    # Drop at -0.1 cm/s = -0.001 m/s => storage = 0.1 * (-0.001) * 60000 = -6.0 L/min
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "measured_distance_cm": [20.0 + 0.5 * i for i in range(8)],
            "registered_flow_lpm": 0.0,
            "refill_state": "NO_REFILL",
            "refill_flow_lpm": 0.0,
            "pump_current_a": 0.0,
            "pump_voltage_v": 0.0,
        }
    )

    wb_cfg = WaterBalanceConfig(loss_threshold_lpm=0.5, min_persistence_windows=3)
    out = evaluate_water_balance_series(
        df,
        geometry=geom,
        window_size=5,
        filter_config=LevelFilterConfig(rolling_median_window=3, min_median_samples=2, rate_window_min_samples=3),
        water_balance_config=wb_cfg,
    )

    assert len(out) == 8
    # First 2 rows have < 3 samples -> INSUFFICIENT_EVIDENCE
    assert out.loc[0, "detection_status"] == "INSUFFICIENT_EVIDENCE"
    assert out.loc[1, "detection_status"] == "INSUFFICIENT_EVIDENCE"
    # Rows 2, 3 are transient exceedances (consecutive = 1, 2 < 3)
    assert out.loc[2, "persistence_status"] == "TRANSIENT_EXCEEDANCE"
    assert out.loc[2, "detection_status"] == "NORMAL"
    assert out.loc[3, "persistence_status"] == "TRANSIENT_EXCEEDANCE"
    # Row 4 reaches 3 consecutive exceedances -> POSSIBLE_UNEXPLAINED_LOSS
    assert out.loc[4, "persistence_status"] == "PERSISTENT_EXCEEDANCE"
    assert out.loc[4, "detection_status"] == "POSSIBLE_UNEXPLAINED_LOSS"
    assert np.isclose(out.loc[7, "estimated_unexplained_flow_lpm"], 6.0)
