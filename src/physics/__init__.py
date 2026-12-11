"""Hardware-independent physical water-balance detection package for AQUATRACE.

This package implements deterministic unit-aware physical conversion, filtering,
flow calibration, sensor-quality verification, and water-balance estimation:

    Q_unexplained = Q_in - Q_registered - A * (dh / dt)

It is designed for eventual integration with the single-container prototype
(ESP32 + HC-SR04 + ZJ-S201 + INA219 + 12V DC pump) and intentionally keeps all
synthetic ML models and historical Telangana datasets separate.
"""

from src.physics.calibration import (
    ContainerGeometry,
    FlowCalibrationResult,
    FlowMeterCalibration,
    LevelConversionResult,
    UncertaintyConfig,
    convert_distance_series_to_height_cm,
    distance_cm_to_height_cm,
    pulses_to_frequency_hz,
)
from src.physics.filtering import (
    LevelFilterConfig,
    LevelRateEstimate,
    estimate_level_rate_window,
    estimate_ols_slope_window,
    filter_water_level_series,
)
from src.physics.sensor_quality import (
    DetectionStatus,
    PumpState,
    QualityStatus,
    RefillState,
    SensorQualityAssessment,
    SensorQualityConfig,
    assess_sensor_quality,
    detect_frozen_runs,
    infer_pump_state,
)
from src.physics.water_balance import (
    WaterBalanceConfig,
    WaterBalanceResult,
    compute_residual_uncertainty_lpm,
    estimate_water_balance,
    evaluate_water_balance_series,
)

__all__ = [
    "ContainerGeometry",
    "DetectionStatus",
    "FlowCalibrationResult",
    "FlowMeterCalibration",
    "LevelConversionResult",
    "LevelFilterConfig",
    "LevelRateEstimate",
    "PumpState",
    "QualityStatus",
    "RefillState",
    "SensorQualityAssessment",
    "SensorQualityConfig",
    "UncertaintyConfig",
    "WaterBalanceConfig",
    "WaterBalanceResult",
    "assess_sensor_quality",
    "compute_residual_uncertainty_lpm",
    "convert_distance_series_to_height_cm",
    "detect_frozen_runs",
    "distance_cm_to_height_cm",
    "estimate_level_rate_window",
    "estimate_ols_slope_window",
    "estimate_water_balance",
    "evaluate_water_balance_series",
    "filter_water_level_series",
    "infer_pump_state",
    "pulses_to_frequency_hz",
]
