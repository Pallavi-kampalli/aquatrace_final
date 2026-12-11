"""Central configuration for the AQUATRACE synthetic groundwater project.

All datasets, simulations, and models generated from this project represent
100% SYNTHETIC data for research and algorithm development.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVENTS_DIR = DATA_DIR / "events"
METADATA_DIR = DATA_DIR / "metadata"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
VIZ_DIR = REPORTS_DIR / "visualizations"

DEFAULT_SEED = 42
DATA_SOURCE = "SYNTHETIC"

# 12-month simulation window (IST +05:30)
SIM_START_ISO = "2025-01-01T00:00:00+05:30"
SIM_START_DATE = "2025-01-01"
SIM_DAYS = 365
TIMEZONE_OFFSET = "+05:30"

BASE_SAMPLING_INTERVAL_MIN = 15
EVENT_SAMPLING_INTERVAL_MIN = 5
HIGH_FREQ_SAMPLING_INTERVAL_MIN = 1

# Recovery definition: 90% of maximum drawdown recovered
RECOVERY_THRESHOLD_FRACTION = 0.90

# Chronological split boundaries (strictly non-overlapping, no future leakage)
TRAIN_END_DATE = "2025-08-31"
VAL_END_DATE = "2025-10-31"
# Test dates: 2025-11-01 to 2025-12-31

# Synthetic Telangana regional definitions (approximate synthetic centroids)
SYNTHETIC_REGIONS = {
    "TG_REG_NORTH": {
        "name": "North Telangana Synthetic Zone (Adilabad-Nizamabad belt)",
        "lat_center": 19.05,
        "lon_center": 78.55,
        "annual_rain_factor": 1.18,
        "seasonal_amplitude_m": 2.4,
        "baseline_depth_offset_m": -2.0,
    },
    "TG_REG_CENTRAL": {
        "name": "Central Telangana Synthetic Zone (Medak-Siddipet belt)",
        "lat_center": 17.85,
        "lon_center": 78.75,
        "annual_rain_factor": 0.96,
        "seasonal_amplitude_m": 3.1,
        "baseline_depth_offset_m": 1.5,
    },
    "TG_REG_SOUTH": {
        "name": "South Telangana Synthetic Zone (Mahabubnagar-Nagarkurnool belt)",
        "lat_center": 16.65,
        "lon_center": 78.15,
        "annual_rain_factor": 0.78,
        "seasonal_amplitude_m": 3.6,
        "baseline_depth_offset_m": 4.0,
    },
    "TG_REG_EAST": {
        "name": "East Telangana Synthetic Zone (Khammam-Bhadradri belt)",
        "lat_center": 17.45,
        "lon_center": 80.15,
        "annual_rain_factor": 1.22,
        "seasonal_amplitude_m": 2.1,
        "baseline_depth_offset_m": -3.5,
    },
    "TG_REG_WEST": {
        "name": "West Telangana Synthetic Zone (Sangareddy-Vikarabad belt)",
        "lat_center": 17.35,
        "lon_center": 77.85,
        "annual_rain_factor": 0.92,
        "seasonal_amplitude_m": 2.9,
        "baseline_depth_offset_m": 1.0,
    },
}

# Synthetic aquifer categories with distinct hydraulic behaviour
AQUIFER_TYPES = {
    "FRACTURED_GRANITE_SYNTH": {
        "prob": 0.36,
        "base_depth_range": (18.0, 34.0),
        "well_depth_extra": (42.0, 72.0),
        "drawdown_min_range": (4.0, 6.5),
        "drawdown_span_range": (2.5, 4.5),
        "recovery_rate_range": (1.6, 3.2),
        "recharge_lag_days": (20, 32),
        "flow_lpm_range": (85.0, 145.0),
    },
    "GNEISSIC_HARDROCK_SYNTH": {
        "prob": 0.24,
        "base_depth_range": (20.0, 36.0),
        "well_depth_extra": (45.0, 75.0),
        "drawdown_min_range": (4.5, 7.0),
        "drawdown_span_range": (2.5, 5.0),
        "recovery_rate_range": (1.3, 2.8),
        "recharge_lag_days": (22, 35),
        "flow_lpm_range": (75.0, 135.0),
    },
    "WEATHERED_BASALT_SYNTH": {
        "prob": 0.18,
        "base_depth_range": (14.0, 28.0),
        "well_depth_extra": (36.0, 60.0),
        "drawdown_min_range": (3.2, 5.5),
        "drawdown_span_range": (2.0, 3.8),
        "recovery_rate_range": (2.4, 4.4),
        "recharge_lag_days": (14, 24),
        "flow_lpm_range": (100.0, 175.0),
    },
    "ALLUVIAL_SAND_SYNTH": {
        "prob": 0.12,
        "base_depth_range": (10.0, 22.0),
        "well_depth_extra": (28.0, 50.0),
        "drawdown_min_range": (2.2, 4.2),
        "drawdown_span_range": (1.5, 3.0),
        "recovery_rate_range": (3.6, 6.2),
        "recharge_lag_days": (10, 18),
        "flow_lpm_range": (130.0, 220.0),
    },
    "SEDIMENTARY_SHALE_SYNTH": {
        "prob": 0.10,
        "base_depth_range": (16.0, 30.0),
        "well_depth_extra": (38.0, 62.0),
        "drawdown_min_range": (3.8, 6.0),
        "drawdown_span_range": (2.0, 4.0),
        "recovery_rate_range": (1.8, 3.4),
        "recharge_lag_days": (18, 28),
        "flow_lpm_range": (90.0, 155.0),
    },
}

# Illustrative synthetic scenario distribution (Part 6)
EVENT_CLASS_DISTRIBUTION = {
    "NORMAL_AUTHORIZED": 0.40,
    "EXCESS_AUTHORIZED": 0.12,
    "SUSPICIOUS_UNVERIFIED": 0.12,
    "REGIONAL_SEASONAL_DECLINE": 0.12,
    "RAPID_DRAWDOWN": 0.08,
    "SLOW_RECOVERY": 0.08,
    "SENSOR_FAULT": 0.04,
    "PUMP_STATUS_MISMATCH": 0.04,
}

SEASONAL_PERIODS = (
    "WINTER",
    "PRE_MONSOON",
    "SOUTHWEST_MONSOON",
    "POST_MONSOON",
)

FORBIDDEN_LEAKAGE_COLUMNS = {
    "scenario_id",
    "event_id",
    "data_source",
    "event_label",
    "extraction_authorization_status",
}
