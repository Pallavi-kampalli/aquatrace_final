"""Comprehensive 20-scenario regression tests hardening every audit defect in src/physics/."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.physics import (
    ContainerGeometry,
    DetectionStatus,
    LevelFilterConfig,
    QualityStatus,
    RefillState,
    SensorQualityConfig,
    UncertaintyConfig,
    WaterBalanceConfig,
    detect_frozen_runs,
    estimate_water_balance,
    evaluate_water_balance_series,
    filter_water_level_series,
)


def _geom(area_cm2: float = 2000.0) -> ContainerGeometry:
    return ContainerGeometry(
        sensor_reference_height_cm=100.0,
        cross_sectional_area_cm2=area_cm2,
        min_valid_distance_cm=2.0,
        max_valid_distance_cm=98.0,
    )


def test_01_normal_pump_shutdown_repro_fixed() -> None:
    """Case 1: Exact audit shutdown reproduction never triggers false POSSIBLE_UNEXPLAINED_LOSS."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=9, freq="5s"),
            "measured_distance_cm": [30.0, 30.25, 30.50, 30.75, 31.00, 31.00, 31.00, 31.00, 31.00],
            "registered_flow_lpm": [6.0, 6.0, 6.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0],
            "refill_state": ["NO_REFILL"] * 9,
            "refill_flow_lpm": [0.0] * 9,
            "pump_current_a": [1.5, 1.5, 1.5, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0],
            "pump_voltage_v": [12.0] * 9,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    assert all(st == "NORMAL" for st in out["detection_status"].iloc[2:])
    assert out.loc[5, "pump_state"] == "TRANSITION"
    assert out.loc[5, "estimated_unexplained_flow_lpm"] == pytest.approx(0.0, abs=1e-9)


def test_02_pump_startup_no_false_alert() -> None:
    """Case 2: Normal pump startup (OFF -> ON) produces zero false unexplained-loss alerts."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=8, freq="5s"),
            "measured_distance_cm": [30.0, 30.0, 30.0, 30.0, 30.25, 30.50, 30.75, 31.00],
            "registered_flow_lpm": [0.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0],
            "refill_state": ["NO_REFILL"] * 8,
            "refill_flow_lpm": [0.0] * 8,
            "pump_current_a": [0.0, 0.0, 0.0, 0.0, 1.5, 1.5, 1.5, 1.5],
            "pump_voltage_v": [12.0] * 8,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    assert all(st == "NORMAL" for st in out["detection_status"].iloc[2:])
    assert out.loc[4, "pump_state"] == "TRANSITION"
    assert out.loc[4, "estimated_unexplained_flow_lpm"] == pytest.approx(0.0, abs=1e-9)


def test_03_registered_extraction_steady_flow() -> None:
    """Case 3: Steady registered extraction across series yields exact zero residual."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=7, freq="5s"),
            "measured_distance_cm": [30.0 + 0.25 * i for i in range(7)],
            "registered_flow_lpm": [6.0] * 7,
            "refill_state": ["NO_REFILL"] * 7,
            "refill_flow_lpm": [0.0] * 7,
            "pump_current_a": [1.5] * 7,
            "pump_voltage_v": [12.0] * 7,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    assert all(out.loc[2:, "detection_status"] == "NORMAL")
    assert np.allclose(out.loc[2:, "estimated_unexplained_flow_lpm"], 0.0, atol=1e-9)


def test_04_and_05_unmonitored_and_simultaneous_extraction() -> None:
    """Cases 4 & 5: Unmonitored pump-off extraction & simultaneous extraction compute exact L/min."""
    ts = pd.date_range("2026-01-01T12:00:00Z", periods=6, freq="5s")
    # Case 4: Pump OFF, drop -0.025 cm/s -> 3.0 L/min unmonitored
    res4 = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0 + 0.125 * i for i in range(6)],
        geometry=_geom(2000.0),
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res4.estimated_unexplained_flow_lpm == pytest.approx(3.0, abs=1e-9)
    assert res4.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS

    # Case 5: Simultaneous pump (4.0 L/min) + manual outlet (2.5 L/min) = 6.5 L/min drop (-0.0541667 cm/s)
    drop_cm_per_s = 6.5 / (0.06 * 2000.0)
    res5 = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[20.0 + drop_cm_per_s * 5.0 * i for i in range(6)],
        geometry=_geom(2000.0),
        registered_flow_lpm=4.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res5.estimated_unexplained_flow_lpm == pytest.approx(2.5, abs=1e-9)
    assert res5.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS


def test_06_simultaneous_refill_and_pumping() -> None:
    """Case 6: Simultaneous pump extraction (4.0 L/min) and measured refill (6.0 L/min)."""
    ts = pd.date_range("2026-01-01T12:00:00Z", periods=6, freq="5s")
    # Net inflow = +2.0 L/min -> dh/dt = +2.0 / 120 = +1/60 cm/s -> distance shrinks
    dh_dt = 2.0 / (0.06 * 2000.0)
    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[60.0 - dh_dt * 5.0 * i for i in range(6)],
        geometry=_geom(2000.0),
        registered_flow_lpm=[4.0] * 6,
        refill_state=[RefillState.MEASURED_REFILL] * 6,
        refill_flow_lpm=[6.0] * 6,
        pump_current_a=[1.5] * 6,
        pump_voltage_v=[12.0] * 6,
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.pump_state == "ON"
    assert res.refill_state == "MEASURED_REFILL"
    assert res.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-9)
    assert res.detection_status == DetectionStatus.NORMAL


def test_07_refill_transition_within_window_insufficient_evidence() -> None:
    """Case 7: Mixing NO_REFILL and MEASURED_REFILL inside one window yields INSUFFICIENT_EVIDENCE."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=6, freq="5s"),
            "measured_distance_cm": [50.0, 50.0, 50.0, 49.5, 49.0, 48.5],
            "registered_flow_lpm": [0.0] * 6,
            "refill_state": ["NO_REFILL", "NO_REFILL", "NO_REFILL", "MEASURED_REFILL", "MEASURED_REFILL", "MEASURED_REFILL"],
            "refill_flow_lpm": [0.0, 0.0, 0.0, 12.0, 12.0, 12.0],
            "pump_current_a": [0.0] * 6,
            "pump_voltage_v": [0.0] * 6,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    # Row 3..5 windows span both NO_REFILL and MEASURED_REFILL
    for idx in (3, 4, 5):
        assert out.loc[idx, "refill_state"] == "TRANSITION"
        assert out.loc[idx, "detection_status"] == "INSUFFICIENT_EVIDENCE"
        assert "REFILL_STATE_TRANSITION_IN_WINDOW" in out.loc[idx, "quality_flags"]


def test_08_single_spike_sliding_through_windows_never_reenters_ols() -> None:
    """Case 8: Exact -8.75 cm audit spike stays rejected as windows slide across indices 4..8."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=9, freq="5s"),
            "measured_distance_cm": [30.0, 30.25, 30.50, 30.75, 22.0, 31.25, 31.50, 31.75, 32.00],
            "registered_flow_lpm": [6.0] * 9,
            "refill_state": ["NO_REFILL"] * 9,
            "refill_flow_lpm": [0.0] * 9,
            "pump_current_a": [1.5] * 9,
            "pump_voltage_v": [12.0] * 9,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    for idx in range(4, 9):
        assert out.loc[idx, "detection_status"] == "NORMAL"
        assert out.loc[idx, "estimated_unexplained_flow_lpm"] == pytest.approx(0.0, abs=1e-9)


def test_09_and_10_frozen_readings_across_series_and_recovery_after_change() -> None:
    """Cases 9 & 10: 12 frozen rows detected even with window_size=5, then resets on real change/NaN."""
    # Frozen sequence (12 identical) -> SENSOR_FAULT from index 9..11, then genuine drain resumes -> NORMAL
    distances = [40.0] * 12 + [40.5, 41.0, 41.5, 42.0, 42.5, 43.0]
    n = len(distances)
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=n, freq="5s"),
            "measured_distance_cm": distances,
            "registered_flow_lpm": [0.0] * n,
            "refill_state": ["NO_REFILL"] * n,
            "refill_flow_lpm": [0.0] * n,
            "pump_current_a": [0.0] * n,
            "pump_voltage_v": [0.0] * n,
        }
    )
    out = evaluate_water_balance_series(
        df,
        geometry=_geom(2000.0),
        window_size=5,
        quality_config=SensorQualityConfig(frozen_min_samples=10, frozen_min_duration_s=20.0),
    )
    # Before reaching 10 samples (<10): NOT frozen
    assert out.loc[5, "detection_status"] == "NORMAL"
    # Indices 9, 10, 11 have >= 10 samples over >= 45s -> SENSOR_FAULT
    for idx in (9, 10, 11):
        assert out.loc[idx, "measurement_quality"] == "INVALID"
        assert out.loc[idx, "detection_status"] == "SENSOR_FAULT"
        assert "FROZEN_ULTRASONIC_READINGS" in out.loc[idx, "quality_flags"]

    # Once genuine changes arrive at idx >= 12, frozen state resets cleanly
    assert "FROZEN_ULTRASONIC_READINGS" not in out.loc[15, "quality_flags"]
    assert out.loc[15, "measurement_quality"] == "VALID"

    # Also verify missing observation resets detect_frozen_runs directly
    t_s = np.arange(15, dtype=float) * 2.0
    h_gap = np.array([50.0] * 6 + [np.nan] + [50.0] * 8)
    mask_gap = detect_frozen_runs(t_s, h_gap, SensorQualityConfig(frozen_min_samples=10))
    assert not np.any(mask_gap)


def test_11_long_telemetry_gaps_time_aware_plausibility() -> None:
    """Case 11: 60s gap during plausible slow draining is VALID unless max_rate_sample_gap_s triggers."""
    base = pd.Timestamp("2026-01-01T12:00:00Z")
    offsets_s = [0.0, 5.0, 10.0, 70.0, 75.0, 80.0]  # 60s dropout followed by 3 valid post-gap samples
    ts = [base + pd.Timedelta(seconds=s) for s in offsets_s]
    # Plausible slow drain at 0.5 cm/s (40 cm total drop over 80s -> dh=30 cm across 60s gap, below 5 cm/s)
    geom_tall = ContainerGeometry(sensor_reference_height_cm=150.0, cross_sectional_area_cm2=2000.0)
    distances = [20.0 + 0.5 * s for s in offsets_s]

    res_allowed = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom_tall,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
        filter_config=LevelFilterConfig(rolling_median_window=5, min_median_samples=3, max_rate_sample_gap_s=None),
        quality_config=SensorQualityConfig(max_plausible_rate_cm_per_s=5.0),
    )
    assert res_allowed.measurement_quality == QualityStatus.VALID
    assert "IMPLAUSIBLE_LEVEL_CHANGE" not in res_allowed.quality_flags

    # When explicit max_rate_sample_gap_s=30s is configured, 60s gap returns INSUFFICIENT_EVIDENCE (not SENSOR_FAULT)
    res_gap_guarded = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom_tall,
        registered_flow_lpm=0.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
        filter_config=LevelFilterConfig(rolling_median_window=5, min_median_samples=3, max_rate_sample_gap_s=30.0),
    )
    assert res_gap_guarded.measurement_quality == QualityStatus.INSUFFICIENT_DATA
    assert res_gap_guarded.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert "SAMPLING_GAP_EXCEEDS_MAX" in res_gap_guarded.quality_flags


def test_12_equipment_anomalies_and_debounce() -> None:
    """Case 12: Persistent pump-vs-flow mismatch classifies EQUIPMENT_ANOMALY, distinct from SENSOR_FAULT."""
    # Warmup idx 0..1 has <3 level samples -> INSUFFICIENT_DATA.
    # idx=2 is 1st valid-window mismatch (debounced to INSUFFICIENT_EVIDENCE),
    # idx=3+ is 2nd consecutive mismatch -> EQUIPMENT_ANOMALY with SUSPECT quality.
    df_stall = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=7, freq="5s"),
            "measured_distance_cm": [40.0] * 7,
            "registered_flow_lpm": [0.0] * 7,
            "refill_state": ["NO_REFILL"] * 7,
            "refill_flow_lpm": [0.0] * 7,
            "pump_current_a": [1.8] * 7,
            "pump_voltage_v": [12.0] * 7,
        }
    )
    cfg = WaterBalanceConfig(mismatch_persistence_windows=2)
    out = evaluate_water_balance_series(df_stall, geometry=_geom(2000.0), window_size=4, water_balance_config=cfg)
    assert out.loc[2, "measurement_quality"] == "SUSPECT"
    assert out.loc[2, "detection_status"] == "INSUFFICIENT_EVIDENCE"
    assert out.loc[2, "persistence_status"] == "TRANSIENT_EQUIPMENT_MISMATCH"
    assert out.loc[3, "measurement_quality"] == "SUSPECT"
    assert out.loc[3, "detection_status"] == "EQUIPMENT_ANOMALY"

    # Single-window helper with mismatch_persistence_windows=1 cleanly classifies Pump OFF + nonzero flow
    ts = pd.date_range("2026-01-01T12:00:00Z", periods=5, freq="5s")
    res_siphon = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[40.0, 40.1, 40.2, 40.3, 40.4],
        geometry=_geom(2000.0),
        registered_flow_lpm=2.4,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
        water_balance_config=WaterBalanceConfig(mismatch_persistence_windows=1),
    )
    assert res_siphon.detection_status == DetectionStatus.EQUIPMENT_ANOMALY
    assert "PUMP_OFF_NONZERO_FLOW_MISMATCH" in res_siphon.quality_flags


def test_13_sensor_fault_and_no_stale_geometry_contamination() -> None:
    """Case 13: Out-of-range HC-SR04 triggers SENSOR_FAULT once without poisoning healthy follow-up windows."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=8, freq="5s"),
            "measured_distance_cm": [30.0, 30.25, 30.50, 120.0, 31.00, 31.25, 31.50, 31.75],
            "registered_flow_lpm": [6.0] * 8,
            "refill_state": ["NO_REFILL"] * 8,
            "refill_flow_lpm": [0.0] * 8,
            "pump_current_a": [1.5] * 8,
            "pump_voltage_v": [12.0] * 8,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    assert out.loc[3, "detection_status"] == "SENSOR_FAULT"
    assert out.loc[3, "measurement_quality"] == "INVALID"
    # Immediately on idx=4 when healthy level returns (and idx=3 is NaN'd out), residual stays exact 0 and NORMAL
    assert out.loc[4, "measurement_quality"] == "VALID"
    assert out.loc[4, "detection_status"] == "NORMAL"
    assert "HISTORICAL_BAD_LEVEL_SKIPPED" in out.loc[4, "quality_flags"]
    assert out.loc[4, "estimated_unexplained_flow_lpm"] == pytest.approx(0.0, abs=1e-9)


def test_14_variable_container_geometry_integrated_volume() -> None:
    """Case 14: Conical frustum A(h)=pi*(10 + 0.5*h)^2 conserves V(h) exactly unlike endpoint A."""
    area_fn = lambda h: math.pi * (10.0 + 0.5 * h) ** 2
    geom_var = ContainerGeometry(
        sensor_reference_height_cm=100.0,
        area_lookup_cm2=area_fn,
        min_valid_distance_cm=2.0,
        max_valid_distance_cm=98.0,
    )
    # Exact analytical volume of truncated cone V(h) = pi/3 * ((10 + 0.5h)^3 - 10^3) / 0.5 / 1000 L
    def exact_v_litres(h: float) -> float:
        r0 = 10.0
        r1 = 10.0 + 0.5 * h
        return (math.pi * h / 3.0) * (r0**2 + r0 * r1 + r1**2) / 1000.0

    assert geom_var.volume_at_height_litres(60.0) == pytest.approx(exact_v_litres(60.0), abs=1e-9)

    # Simulate exact constant registered outflow of 12.0 L/min (0.2 L/s) out of conical tank
    ts = pd.date_range("2026-01-01T12:00:00Z", periods=6, freq="5s")
    v0 = exact_v_litres(70.0)
    distances: list[float] = []
    for i in range(6):
        v_target = v0 - 0.2 * (5.0 * i)
        # Invert exact analytical V(h): (10 + 0.5h)^3 = 1000 + (3 * 0.5 * 1000 * v_target) / pi
        r_cubed = 1000.0 + (1500.0 * v_target) / math.pi
        h_exact = (r_cubed ** (1.0 / 3.0) - 10.0) / 0.5
        distances.append(100.0 - h_exact)

    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=geom_var,
        registered_flow_lpm=12.0,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=2.0,
        pump_voltage_v=12.0,
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.storage_change_rate_lpm == pytest.approx(-12.0, abs=1e-6)
    assert res.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-6)
    assert res.detection_status == DetectionStatus.NORMAL


def test_15_negative_residuals_series() -> None:
    """Case 15: Negative residuals remain unclipped across series evaluation."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=6, freq="5s"),
            "measured_distance_cm": [30.0 + 0.2 * i for i in range(6)],  # drop -4.8 L/min
            "registered_flow_lpm": [6.0] * 6,  # meter reads 6.0 -> residual -1.2 L/min
            "refill_state": ["NO_REFILL"] * 6,
            "refill_flow_lpm": [0.0] * 6,
            "pump_current_a": [1.5] * 6,
            "pump_voltage_v": [12.0] * 6,
        }
    )
    out = evaluate_water_balance_series(df, geometry=_geom(2000.0), window_size=5)
    assert out.loc[5, "estimated_unexplained_flow_lpm"] == pytest.approx(-1.2, abs=1e-9)
    assert out.loc[5, "persistence_status"] == "NEGATIVE_RESIDUAL"
    assert out.loc[5, "detection_status"] == "NORMAL"


def test_16_hysteresis_and_recommended_production_config() -> None:
    """Case 16: Production config blocks 1 noisy spike; hysteresis prevents chatter around threshold."""
    # Construct residuals cleanly using Q_reg=0 and chosen steady/stepped drop rates on 5s ticks
    # 1.0 L/min on A=2000 cm2 => dh = -5 / 120 cm per 5s = -0.0416667 cm per 5s
    wb_cfg = WaterBalanceConfig.recommended_production(
        loss_threshold_lpm=1.0,
        release_threshold_lpm=0.6,
        min_persistence_windows=2,
        release_persistence_windows=2,
        require_uncertainty_for_alert=False,
    )
    # Build piecewise height series with 3-sample windows (t=0,5,10...) so each trailing window reflects latest loss:
    # Actually test state machine directly across noisy sequence via alert_currently_active handoff
    geom = _geom(1000.0)  # 0.06 * 1000 * dh_dt = 60 * dh_dt L/min
    ts = pd.date_range("2026-01-01T12:00:00Z", periods=3, freq="5s")

    def step_q(q_loss: float, state: tuple[int, int, bool]) -> tuple[object, tuple[int, int, bool]]:
        # dh/dt = -q_loss / 60 cm/s -> +q_loss / 60 * 5 cm distance per 5s
        d = [20.0 + (q_loss / 60.0) * 5.0 * i for i in range(3)]
        res = estimate_water_balance(
            timestamps=ts,
            measured_distance_cm=d,
            geometry=geom,
            registered_flow_lpm=0.0,
            refill_state=RefillState.NO_REFILL,
            refill_flow_lpm=0.0,
            pump_current_a=0.0,
            pump_voltage_v=0.0,
            filter_config=LevelFilterConfig(rolling_median_window=3, min_median_samples=2, rate_window_min_samples=3),
            water_balance_config=wb_cfg,
            prior_exceedances=state[0],
            prior_below_release=state[1],
            alert_currently_active=state[2],
        )
        return res, (res.consecutive_exceedances, res.consecutive_below_release, res.alert_active)

    st = (0, 0, False)
    # Single noisy exceedance (1.2 L/min >= 1.0) must NOT alert when min_persistence=2
    r1, st = step_q(1.2, st)
    assert r1.detection_status == DetectionStatus.NORMAL and r1.persistence_status == "TRANSIENT_EXCEEDANCE"

    # Second consecutive exceedance enters alert
    r2, st = step_q(1.2, st)
    assert r2.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS and r2.alert_active is True

    # Oscillate down into hysteresis band [0.6, 1.0) -> 0.8 L/min must HOLD alert
    r3, st = step_q(0.8, st)
    assert r3.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS
    assert r3.persistence_status == "HYSTERESIS_HOLD"

    # Drop once below release threshold (0.4 < 0.6) -> 1 < release_persistence(2), still HOLD pending release
    r4, st = step_q(0.4, st)
    assert r4.detection_status == DetectionStatus.POSSIBLE_UNEXPLAINED_LOSS
    assert r4.persistence_status == "HYSTERESIS_RELEASE_PENDING"

    # Second consecutive drop below release (0.3 < 0.6) -> clears cleanly to NORMAL
    r5, st = step_q(0.3, st)
    assert r5.detection_status == DetectionStatus.NORMAL
    assert r5.persistence_status == "HYSTERESIS_RELEASED"
    assert r5.alert_active is False


def test_17_and_18_missing_flow_and_missing_refill_never_substitute_zero() -> None:
    """Cases 17 & 18: Missing flow below coverage or missing refill flow returns INSUFFICIENT_EVIDENCE."""
    ts = pd.date_range("2026-01-01T12:00:00Z", periods=5, freq="5s")
    # 3 of 5 flow readings missing (coverage 0.4 < 0.6) during dropping tank -> never substituted with 0!
    res_miss_q = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0 + 0.25 * i for i in range(5)],
        geometry=_geom(2000.0),
        registered_flow_lpm=[6.0, None, np.nan, None, 6.0],
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res_miss_q.measurement_quality == QualityStatus.INSUFFICIENT_DATA
    assert res_miss_q.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert res_miss_q.estimated_unexplained_flow_lpm is None

    # UNMEASURED_REFILL or MISSING_MEASURED_REFILL_FLOW -> INSUFFICIENT_EVIDENCE
    res_miss_ref = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[40.0] * 5,
        geometry=_geom(2000.0),
        registered_flow_lpm=0.0,
        refill_state=RefillState.UNMEASURED_REFILL,
        refill_flow_lpm=None,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_miss_ref.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert res_miss_ref.estimated_unexplained_flow_lpm is None


def test_19_irregular_timestamps_with_step_flow() -> None:
    """Case 19: Irregular intervals integrate cumulative flow and level slope consistently."""
    base = pd.Timestamp("2026-01-01T12:00:00Z")
    offsets_s = [0.0, 2.0, 7.0, 15.0, 18.0, 28.0]
    ts = [base + pd.Timedelta(seconds=s) for s in offsets_s]
    # Steady 3.0 L/min registered extraction over uneven intervals -> -0.025 cm/s on 2000 cm^2
    distances = [30.0 + 0.025 * s for s in offsets_s]
    res = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=distances,
        geometry=_geom(2000.0),
        registered_flow_lpm=[3.0] * 6,
        refill_state=[RefillState.NO_REFILL] * 6,
        refill_flow_lpm=[0.0] * 6,
        pump_current_a=[1.2] * 6,
        pump_voltage_v=[12.0] * 6,
    )
    assert res.measurement_quality == QualityStatus.VALID
    assert res.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-9)


def test_20_causal_zscore_rejects_extreme_spike_without_baseline_inflation() -> None:
    """Case 20: Causal past-only z-score rejects massive +500 cm spike without self-masking."""
    timestamps = pd.date_range("2026-01-01T12:00:00Z", periods=8, freq="5s")
    heights = [60.0, 59.5, 59.0, 558.5, 58.0, 57.5, 57.0, 56.5]
    cfg = LevelFilterConfig(
        rolling_median_window=5,
        min_median_samples=3,
        outlier_method="zscore",
        outlier_threshold=3.5,
        mad_floor_cm=0.25,
    )
    filtered = filter_water_level_series(timestamps, heights, cfg)
    assert bool(filtered["is_outlier"].iloc[3]) is True
    assert math.isnan(filtered["filtered_height_cm"].iloc[3])
    # Subsequent true values must remain inliers (558.5 did not poison causal mean/std)
    assert not any(filtered["is_outlier"].iloc[4:])


def test_21_irregular_transitions_and_trapezoidal_safety() -> None:
    """Case 21: Irregular-timestamp startup/shutdown pass interval_step; trapezoidal rejects sharp switches."""
    base = pd.Timestamp("2026-01-01T12:00:00Z")
    offsets_s = [0.0, 2.0, 7.0, 10.0, 16.0, 21.0, 25.0, 32.0]
    ts = [base + pd.Timedelta(seconds=s) for s in offsets_s]
    # Startup at s=10 (idx=3): 0 until s=7, then 6.0 L/min (0.05 cm/s drop) from s=7..32
    d_start = [30.0, 30.0, 30.0, 30.15, 30.45, 30.70, 30.90, 31.25]
    q_start = [0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0, 6.0]
    i_start = [0.0, 0.0, 0.0, 1.5, 1.5, 1.5, 1.5, 1.5]
    df_start = pd.DataFrame(
        {
            "timestamp": ts,
            "measured_distance_cm": d_start,
            "registered_flow_lpm": q_start,
            "refill_state": ["NO_REFILL"] * 8,
            "refill_flow_lpm": [0.0] * 8,
            "pump_current_a": i_start,
            "pump_voltage_v": [12.0] * 8,
        }
    )

    out_step = evaluate_water_balance_series(
        df_start, geometry=_geom(2000.0), window_size=5,
        water_balance_config=WaterBalanceConfig(flow_integration_mode="interval_step"),
    )
    assert all(st == "NORMAL" for st in out_step.loc[2:, "detection_status"])
    assert np.allclose(out_step.loc[2:, "estimated_unexplained_flow_lpm"], 0.0, atol=1e-9)

    out_trap = evaluate_water_balance_series(
        df_start, geometry=_geom(2000.0), window_size=5,
        water_balance_config=WaterBalanceConfig(flow_integration_mode="trapezoidal"),
    )
    # Discontinuous pump transition (windows 3..6) under trapezoidal must return INSUFFICIENT_EVIDENCE, never false loss alert
    for idx in range(3, 7):
        assert out_trap.loc[idx, "detection_status"] == "INSUFFICIENT_EVIDENCE"
        assert "UNSAFE_TRAPEZOIDAL_ACROSS_TRANSITION" in out_trap.loc[idx, "quality_flags"]
    # Window 7 (indices 3..7) is steady ON with constant 6.0 L/min -> exact NORMAL
    assert out_trap.loc[7, "detection_status"] == "NORMAL"
    assert out_trap.loc[7, "estimated_unexplained_flow_lpm"] == pytest.approx(0.0, abs=1e-9)


def test_22_missing_flow_patterns_vs_genuine_zero_flow() -> None:
    """Case 22: Verify steady single gap, transition gap rejection, consecutive gap, boundary gap, and 0 Hz."""
    from src.physics.calibration import FlowMeterCalibration

    ts = pd.date_range("2026-01-01T12:00:00Z", periods=5, freq="5s")
    geom = _geom(2000.0)

    # 22a. One missing interior sample during verified steady pumping -> VALID, clean flag (no MISSING_REGISTERED_FLOW)
    res_steady_1 = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0 + 0.25 * i for i in range(5)],
        geometry=geom,
        registered_flow_lpm=[6.0, 6.0, np.nan, 6.0, 6.0],
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res_steady_1.measurement_quality == QualityStatus.VALID
    assert res_steady_1.detection_status == DetectionStatus.NORMAL
    assert res_steady_1.estimated_unexplained_flow_lpm == pytest.approx(0.0, abs=1e-9)
    assert "PARTIAL_MISSING_REGISTERED_FLOW" in res_steady_1.quality_flags
    assert "MISSING_REGISTERED_FLOW" not in res_steady_1.quality_flags

    # 22b. One missing interior sample across a transition [6,6,6,NaN,0] -> never stretches 0 -> INSUFFICIENT_EVIDENCE
    res_trans_gap = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0, 30.25, 30.50, 30.75, 30.75],
        geometry=geom,
        registered_flow_lpm=[6.0, 6.0, 6.0, np.nan, 0.0],
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=[1.5, 1.5, 1.5, 0.0, 0.0],
        pump_voltage_v=12.0,
    )
    assert res_trans_gap.measurement_quality == QualityStatus.INSUFFICIENT_DATA
    assert res_trans_gap.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert res_trans_gap.estimated_unexplained_flow_lpm is None

    # 22c. Two consecutive missing interior samples even when 3/5 (0.6) present -> rejected
    res_consec = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0 + 0.25 * i for i in range(5)],
        geometry=geom,
        registered_flow_lpm=[6.0, np.nan, np.nan, 6.0, 6.0],
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res_consec.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert "MISSING_CONSECUTIVE_REGISTERED_FLOW_SAMPLES" in res_consec.quality_flags
    assert res_consec.estimated_unexplained_flow_lpm is None

    # 22d. Missing flow at terminal or transition start boundary -> rejected
    res_end_gap = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0 + 0.25 * i for i in range(5)],
        geometry=geom,
        registered_flow_lpm=[6.0, 6.0, 6.0, 6.0, np.nan],
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=1.5,
        pump_voltage_v=12.0,
    )
    assert res_end_gap.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE

    res_start_trans = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[30.0, 30.25, 30.50, 30.75, 31.0],
        geometry=geom,
        registered_flow_lpm=[np.nan, 6.0, 6.0, 6.0, 6.0],
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=[0.0, 1.5, 1.5, 1.5, 1.5],
        pump_voltage_v=12.0,
    )
    assert res_start_trans.detection_status == DetectionStatus.INSUFFICIENT_EVIDENCE
    assert "MISSING_REGISTERED_FLOW_AT_TRANSITION_BOUNDARY" in res_start_trans.quality_flags

    # 22e. Genuine 0.0 Hz idle measurement accepted as exact 0.0 L/min (not missing)
    cal = FlowMeterCalibration(pulses_per_litre=450.0)
    res_zero = estimate_water_balance(
        timestamps=ts,
        measured_distance_cm=[40.0] * 5,
        geometry=geom,
        registered_pulse_frequency_hz=[0.0] * 5,
        flow_calibration=cal,
        refill_state=RefillState.NO_REFILL,
        refill_flow_lpm=0.0,
        pump_current_a=0.0,
        pump_voltage_v=0.0,
    )
    assert res_zero.measurement_quality == QualityStatus.VALID
    assert res_zero.registered_flow_lpm == pytest.approx(0.0)
    assert res_zero.estimated_unexplained_flow_lpm == pytest.approx(0.0)


def test_23_series_alert_preservation_recovery_and_prolonged_outage() -> None:
    """Case 23: Active alert pauses cleanly across INSUFFICIENT_DATA, resumes, recovers, or clears on prolonged loss."""
    geom = _geom(1000.0)  # 60 * dh_dt_cm_per_s = L/min; +2.0 L/min loss => +1/6 cm per 5s
    wb_cfg = WaterBalanceConfig.recommended_production(
        loss_threshold_lpm=1.0,
        release_threshold_lpm=0.6,
        min_persistence_windows=2,
        release_persistence_windows=2,
        max_insufficient_hold_windows=3,
        prolonged_loss_behavior="clear_to_stale",
        require_uncertainty_for_alert=False,
    )
    flt_cfg = LevelFilterConfig(rolling_median_window=3, min_median_samples=2, rate_window_min_samples=3)

    # Sequence of 14 points (5s each):
    # idx 0..7: steady +2.0 L/min extraction (alert enters at idx 3, active through idx 5)
    # idx 6..7: flow telemetry missing (window 6 -> partial single gap at terminal boundary => INSUFFICIENT_EVIDENCE, window 7 => consecutive missing => INSUFFICIENT_EVIDENCE)
    # idx 8: flow returns with leak STILL ongoing (+2.0 L/min) -> must immediately resume POSSIBLE_UNEXPLAINED_LOSS
    # idx 9..13: leak stops (0.0 L/min drop from idx 9 onward) -> window 9..11 still mixed/pending until release_persistence=2 clears!
    step_loss = 2.0 * 5.0 / 60.0
    dists = [20.0 + step_loss * i for i in range(9)] + [20.0 + step_loss * 8] * 5
    flows = [0.0] * 14
    flows[6] = np.nan
    flows[7] = np.nan

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T12:00:00Z", periods=14, freq="5s"),
            "measured_distance_cm": dists,
            "registered_flow_lpm": flows,
            "refill_state": ["NO_REFILL"] * 14,
            "refill_flow_lpm": [0.0] * 14,
            "pump_current_a": [0.0] * 14,
            "pump_voltage_v": [0.0] * 14,
        }
    )

    out = evaluate_water_balance_series(df, geometry=geom, window_size=3, filter_config=flt_cfg, water_balance_config=wb_cfg)

    # Alert enters by idx 3 and stays active at idx 5
    assert out.loc[3, "detection_status"] == "POSSIBLE_UNEXPLAINED_LOSS"
    assert bool(out.loc[5, "alert_active"]) is True
    ex_before_gap = int(out.loc[5, "consecutive_exceedances"])

    # idx 6 & idx 7: temporary INSUFFICIENT_EVIDENCE pauses alert without wiping alert_active or altering counts
    for idx in (6, 7):
        assert out.loc[idx, "detection_status"] == "INSUFFICIENT_EVIDENCE"
        assert pd.isna(out.loc[idx, "estimated_unexplained_flow_lpm"])
        assert bool(out.loc[idx, "alert_active"]) is True
        assert out.loc[idx, "persistence_status"] == "ALERT_PAUSED_INSUFFICIENT_DATA"
        assert int(out.loc[idx, "consecutive_exceedances"]) == ex_before_gap
        assert int(out.loc[idx, "consecutive_below_release"]) == 0

    # idx 8 (gap [6,7] still inside window 6..8): flows at 6,7 are both NaN -> still consecutive missing -> pause window 3?
    # Note: with max_insufficient_hold_windows=3, idx 8 is 3rd insufficient -> clears! So test idx 8 with hold=4 vs 3:
    wb_hold4 = WaterBalanceConfig.recommended_production(
        loss_threshold_lpm=1.0,
        release_threshold_lpm=0.6,
        min_persistence_windows=2,
        release_persistence_windows=2,
        max_insufficient_hold_windows=4,
        prolonged_loss_behavior="clear_to_stale",
        require_uncertainty_for_alert=False,
    )
    out_resume = evaluate_water_balance_series(df, geometry=geom, window_size=3, filter_config=flt_cfg, water_balance_config=wb_hold4)
    # idx 8 still paused (3 < 4), idx 9 (window 7,8,9 has flow[7]=NaN at idx 0 of interval_step? Notice idx 9 has flows [NaN, 0.0, 0.0] -> interval_step valid, residual=(2/3)*2 - ? = +1.0 >= 1.0 -> IMMEDIATELY resumes alert!)
    assert out_resume.loc[8, "detection_status"] == "INSUFFICIENT_EVIDENCE"
    assert bool(out_resume.loc[8, "alert_active"]) is True
    assert out_resume.loc[9, "detection_status"] == "POSSIBLE_UNEXPLAINED_LOSS"
    assert bool(out_resume.loc[9, "alert_active"]) is True
    # By idx 12..13 level has stabilized at 0.0 L/min for 2+ clean windows -> alert releases cleanly to NORMAL
    assert out_resume.loc[13, "detection_status"] == "NORMAL"
    assert bool(out_resume.loc[13, "alert_active"]) is False
    assert out_resume.loc[13, "persistence_status"] in {"HYSTERESIS_RELEASED", "NOT_EXCEEDED"}

    # Prolonged outage (>= max_insufficient_hold_windows=3) clears under clear_to_stale policy
    assert out.loc[8, "detection_status"] == "INSUFFICIENT_EVIDENCE"
    assert out.loc[8, "persistence_status"] == "PROLONGED_TELEMETRY_LOSS_CLEARED"
    assert bool(out.loc[8, "alert_active"]) is False
    assert int(out.loc[8, "consecutive_exceedances"]) == 0

    # hold_indefinitely policy retains alert_active=True across prolonged outage while reporting INSUFFICIENT_EVIDENCE
    wb_indef = WaterBalanceConfig.recommended_production(
        loss_threshold_lpm=1.0,
        release_threshold_lpm=0.6,
        min_persistence_windows=2,
        release_persistence_windows=2,
        max_insufficient_hold_windows=3,
        prolonged_loss_behavior="hold_indefinitely",
        require_uncertainty_for_alert=False,
    )
    out_indef = evaluate_water_balance_series(df, geometry=geom, window_size=3, filter_config=flt_cfg, water_balance_config=wb_indef)
    assert out_indef.loc[8, "detection_status"] == "INSUFFICIENT_EVIDENCE"
    assert out_indef.loc[8, "persistence_status"] == "ALERT_PAUSED_INSUFFICIENT_DATA"
    assert bool(out_indef.loc[8, "alert_active"]) is True

