"""Reproducible end-to-end synthetic dataset generator for AQUATRACE.

Usage:
    python -m src.simulation.generate_dataset --seed 42
"""

from __future__ import annotations

import argparse
import time
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SEED,
    EVENTS_DIR,
    METADATA_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    SIM_DAYS,
    SIM_START_DATE,
    VIZ_DIR,
)
from src.processing.event_extraction import build_extraction_recovery_events
from src.processing.fingerprint_features import build_well_fingerprint_dataset
from src.processing.seasonal_features import build_seasonal_groundwater_dataset
from src.simulation.groundwater_dynamics import (
    generate_well_population,
    simulate_regional_climate_and_trends,
    simulate_single_well_timeseries,
)
from src.simulation.scenario_generator import generate_all_scenarios


def build_dataset_dictionary() -> pd.DataFrame:
    """Create a complete column-level dictionary across all generated AQUATRACE datasets."""
    entries: List[Tuple[str, str, str, str, str, str]] = [
        # wells.csv
        ("wells.csv", "well_id", "string", "identifier", "metadata", "Unique synthetic borewell identifier (AQW-001 to AQW-050)."),
        ("wells.csv", "region_id", "string", "categorical", "metadata", "Synthetic Telangana monitoring region identifier (5 regions)."),
        ("wells.csv", "latitude", "float", "degrees_north", "metadata", "Synthetic approximate latitude in Telangana (not a real well location)."),
        ("wells.csv", "longitude", "float", "degrees_east", "metadata", "Synthetic approximate longitude in Telangana (not a real well location)."),
        ("wells.csv", "coordinate_type", "string", "categorical", "metadata", "Explicit tag confirming coordinates are SYNTHETIC_APPROXIMATE."),
        ("wells.csv", "baseline_resting_water_depth_m", "float", "meters (m)", "metadata", "Well-specific baseline depth to water below measuring reference point."),
        ("wells.csv", "aquifer_type", "string", "categorical", "metadata", "Synthetic hydrogeological aquifer category."),
        ("wells.csv", "well_depth_m", "float", "meters (m)", "metadata", "Total drilled depth of the synthetic borewell below reference point."),
        ("wells.csv", "normal_drawdown_range_m", "string", "meters (m)", "metadata", "Expected normal pumping drawdown interval (min-max m) for this well."),
        ("wells.csv", "normal_drawdown_min_m", "float", "meters (m)", "metadata", "Lower bound of normal pumping drawdown for this well."),
        ("wells.csv", "normal_drawdown_max_m", "float", "meters (m)", "metadata", "Upper bound of normal pumping drawdown for this well."),
        ("wells.csv", "typical_recovery_rate_m_per_hour", "float", "meters/hour (m/h)", "metadata", "Characteristic post-shutdown recovery speed for this well."),
        ("wells.csv", "normal_pump_duration_min", "integer", "minutes (min)", "metadata", "Typical single pumping session duration for this well."),
        ("wells.csv", "typical_daily_pumping_sessions", "float", "sessions/day", "metadata", "Expected daily count of routine pumping cycles."),
        ("wells.csv", "authorized_daily_extraction_limit_litres", "float", "litres (L)", "metadata", "Registered daily extraction quota for this borewell."),
        ("wells.csv", "installation_date", "string (ISO date)", "YYYY-MM-DD", "metadata", "Synthetic sensor installation date."),
        ("wells.csv", "sensor_sampling_interval_min", "integer", "minutes (min)", "metadata", "Baseline telemetry cadence (15 min baseline; 5/1 min around events)."),
        ("wells.csv", "nominal_pump_current_a", "float", "amperes (A)", "metadata", "Expected steady-state motor current during normal pumping."),
        ("wells.csv", "nominal_flow_rate_lpm", "float", "litres/minute (L/min)", "metadata", "Simulated pump discharge rate (internal hydraulic parameter)."),
        ("wells.csv", "has_flow_meter", "boolean", "boolean", "metadata", "Whether an inline flow meter is simulated on the borewell."),
        ("wells.csv", "recharge_lag_days", "integer", "days", "metadata", "Characteristic infiltration lag from rainfall to aquifer response."),
        ("wells.csv", "data_source", "string", "constant", "metadata", "Provenance flag, always SYNTHETIC."),
        # well_monitoring.csv
        ("well_monitoring.csv", "timestamp", "string (ISO 8601)", "ISO 8601 (+05:30)", "raw_sensor_reading", "Observation timestamp in IST (+05:30)."),
        ("well_monitoring.csv", "well_id", "string", "identifier", "raw_sensor_reading", "Foreign key to wells.csv."),
        ("well_monitoring.csv", "region_id", "string", "categorical", "metadata", "Region identifier of the monitored borewell."),
        ("well_monitoring.csv", "water_level_depth_m", "float", "meters (m)", "raw_sensor_reading", "Depth to water below measuring reference point; larger = deeper. Null when missing."),
        ("well_monitoring.csv", "pump_status", "string", "ON / OFF", "raw_sensor_reading", "Reported telemetry state of the pump relay."),
        ("well_monitoring.csv", "pump_current_a", "float", "amperes (A)", "raw_sensor_reading", "Measured motor current draw."),
        ("well_monitoring.csv", "rainfall_mm", "float", "millimetres (mm)", "raw_sensor_reading", "Daily rainfall value (mm) repeated consistently across readings on the same well-date."),
        ("well_monitoring.csv", "sensor_status", "string", "categorical", "raw_sensor_reading", "Sensor health flag (OK, MISSING_READING, DRIFT_SUSPECTED, OUTLIER_SPIKE)."),
        ("well_monitoring.csv", "scenario_id", "string", "identifier", "simulation_label", "Scenario identifier (BASELINE_NORMAL or SCN_2025_XXXX). Never use as ML feature."),
        ("well_monitoring.csv", "data_source", "string", "constant", "metadata", "Provenance flag, always SYNTHETIC."),
        # well_fingerprint.csv
        ("well_fingerprint.csv", "well_id", "string", "identifier", "metadata", "Foreign key to wells.csv."),
        ("well_fingerprint.csv", "observation_date", "string (ISO date)", "YYYY-MM-DD", "metadata", "Calendar date of daily behavioral summary."),
        ("well_fingerprint.csv", "resting_water_level_m", "float", "meters (m)", "calculated_feature", "Median of valid settled pump-OFF water-level depth readings."),
        ("well_fingerprint.csv", "resting_level_variability_m", "float", "meters (m)", "calculated_feature", "Standard deviation of valid settled pump-OFF readings."),
        ("well_fingerprint.csv", "drawdown_m", "float", "meters (m)", "calculated_feature", "Mean pumping drawdown across sessions on observation_date."),
        ("well_fingerprint.csv", "maximum_drawdown_m", "float", "meters (m)", "calculated_feature", "Maximum pumping drawdown observed on observation_date."),
        ("well_fingerprint.csv", "drawdown_rate_m_per_hour", "float", "meters/hour (m/h)", "calculated_feature", "Mean drawdown divided by elapsed pumping duration."),
        ("well_fingerprint.csv", "recovery_rate_m_per_hour", "float", "meters/hour (m/h)", "calculated_feature", "Mean post-shutdown water-level recovery speed."),
        ("well_fingerprint.csv", "recovery_time_min", "float", "minutes (min)", "calculated_feature", "Mean time to recover 90% of drawdown after pump stops; null if censored/none."),
        ("well_fingerprint.csv", "pump_duration_min", "float", "minutes (min)", "calculated_feature", "Total ON duration integrated from pump_status transitions."),
        ("well_fingerprint.csv", "pumping_sessions_per_day", "integer", "count/day", "calculated_feature", "Count of distinct OFF->ON pump transitions on observation_date."),
        ("well_fingerprint.csv", "average_pump_current_a", "float", "amperes (A)", "calculated_feature", "Mean motor current during pump-ON readings; null on rest days."),
        ("well_fingerprint.csv", "water_level_variability_m", "float", "meters (m)", "calculated_feature", "Standard deviation of valid water-level readings across the day."),
        ("well_fingerprint.csv", "fingerprint_deviation_score", "float", "dimensionless z-RMS", "calculated_feature", "Deviation relative to this individual well's training-period normal baseline."),
        ("well_fingerprint.csv", "scenario_id", "string", "identifier", "simulation_label", "Dominant non-baseline scenario_id on date, or BASELINE_NORMAL."),
        ("well_fingerprint.csv", "feature_quality_flag", "string", "categorical", "calculated_feature", "Data completeness flag (VALID, NO_PUMPING_REST_DAY, PARTIAL_RECOVERY, SENSOR_DEGRADED)."),
        ("well_fingerprint.csv", "data_source", "string", "constant", "metadata", "Provenance flag, always SYNTHETIC."),
        # seasonal_groundwater.csv
        ("seasonal_groundwater.csv", "date", "string (ISO date)", "YYYY-MM-DD", "metadata", "Calendar date."),
        ("seasonal_groundwater.csv", "region_id", "string", "categorical", "metadata", "Synthetic Telangana region identifier."),
        ("seasonal_groundwater.csv", "well_id", "string", "identifier", "metadata", "Foreign key to wells.csv."),
        ("seasonal_groundwater.csv", "daily_rainfall_mm", "float", "millimetres (mm)", "calculated_feature", "Single consistent daily rainfall for well on date (not summed across repeated readings)."),
        ("seasonal_groundwater.csv", "rolling_7_day_rainfall_mm", "float", "millimetres (mm)", "calculated_feature", "Causal trailing 7-day rolling rainfall sum."),
        ("seasonal_groundwater.csv", "monthly_rainfall_mm", "float", "millimetres (mm)", "calculated_feature", "Causal month-to-date cumulative rainfall up to date."),
        ("seasonal_groundwater.csv", "cumulative_30_day_rainfall_mm", "float", "millimetres (mm)", "calculated_feature", "Causal trailing 30-day rainfall sum."),
        ("seasonal_groundwater.csv", "seasonal_period", "string", "categorical", "metadata", "Telangana season: WINTER, PRE_MONSOON, SOUTHWEST_MONSOON, POST_MONSOON."),
        ("seasonal_groundwater.csv", "regional_groundwater_trend_m", "float", "meters (m)", "calculated_feature", "Causal 7-day regional median depth anomaly relative to well baselines."),
        ("seasonal_groundwater.csv", "nearby_well_average_depth_m", "float", "meters (m)", "calculated_feature", "Mean resting depth of peer wells in the same region (excluding target well)."),
        ("seasonal_groundwater.csv", "nearby_well_count", "integer", "count", "calculated_feature", "Number of valid peer wells contributing to nearby_well_average_depth_m."),
        ("seasonal_groundwater.csv", "regional_decline_indicator", "string", "categorical", "calculated_feature", "Regional stress state: NORMAL, WATCH_REGIONAL_DECLINE, or REGIONAL_DECLINE."),
        ("seasonal_groundwater.csv", "data_source", "string", "constant", "metadata", "Provenance flag, always SYNTHETIC."),
        # extraction_recovery_events.csv
        ("extraction_recovery_events.csv", "event_id", "string", "identifier", "metadata", "Unique labelled event identifier (EVT_2025_XXXX)."),
        ("extraction_recovery_events.csv", "scenario_id", "string", "identifier", "simulation_label", "Matching scenario_id in well_monitoring.csv."),
        ("extraction_recovery_events.csv", "well_id", "string", "identifier", "metadata", "Foreign key to wells.csv."),
        ("extraction_recovery_events.csv", "region_id", "string", "categorical", "metadata", "Region identifier of the borewell."),
        ("extraction_recovery_events.csv", "event_start_time", "string (ISO 8601)", "ISO 8601 (+05:30)", "metadata", "Event pumping start timestamp."),
        ("extraction_recovery_events.csv", "event_end_time", "string (ISO 8601)", "ISO 8601 (+05:30)", "metadata", "Event pumping end timestamp."),
        ("extraction_recovery_events.csv", "pump_duration_min", "float", "minutes (min)", "calculated_feature", "Duration between event_start_time and event_end_time."),
        ("extraction_recovery_events.csv", "authorized_volume_litres", "float", "litres (L)", "metadata", "Per-event authorized extraction allowance."),
        ("extraction_recovery_events.csv", "actual_volume_litres", "float", "litres (L)", "raw_sensor_reading", "Simulated flow-meter volume; null whenever flow meter is unavailable."),
        ("extraction_recovery_events.csv", "extraction_authorization_status", "string", "categorical", "simulation_label", "Simulated authorization flag (AUTHORIZED or UNVERIFIED)."),
        ("extraction_recovery_events.csv", "event_label", "string", "categorical", "simulation_label", "Synthetic scenario class label (8 classes). Never use as ML input feature."),
        ("extraction_recovery_events.csv", "pre_pumping_resting_level_m", "float", "meters (m)", "calculated_feature", "Median valid idle water-level depth prior to event_start_time."),
        ("extraction_recovery_events.csv", "maximum_drawdown_m", "float", "meters (m)", "calculated_feature", "Max depth during pumping minus pre_pumping_resting_level_m."),
        ("extraction_recovery_events.csv", "drawdown_rate_m_per_hour", "float", "meters/hour (m/h)", "calculated_feature", "Maximum drawdown divided by pump duration in hours."),
        ("extraction_recovery_events.csv", "recovery_rate_m_per_hour", "float", "meters/hour (m/h)", "calculated_feature", "Post-shutdown water-level recovery speed derived from Dataset 1."),
        ("extraction_recovery_events.csv", "recovery_time_min", "float", "minutes (min)", "calculated_feature", "Minutes after pump stop to recover 90% of maximum drawdown; null if censored/fault."),
        ("extraction_recovery_events.csv", "recovery_threshold_fraction", "float", "fraction (0-1)", "metadata", "Explicit recovery threshold definition (0.90 = 90% drawdown recovered)."),
        ("extraction_recovery_events.csv", "event_quality", "string", "categorical", "calculated_feature", "Observation quality: COMPLETE, PARTIAL_RECOVERY_CENSORED, DEGRADED_SENSOR, NO_DRAWDOWN_DETECTED."),
        ("extraction_recovery_events.csv", "data_source", "string", "constant", "metadata", "Provenance flag, always SYNTHETIC."),
    ]
    return pd.DataFrame(
        entries,
        columns=["dataset", "column_name", "data_type", "unit", "field_origin", "description"],
    )


def ensure_directories() -> None:
    """Create all required AQUATRACE output directories."""
    for d in (RAW_DIR, PROCESSED_DIR, EVENTS_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, VIZ_DIR):
        d.mkdir(parents=True, exist_ok=True)


def run_generation(seed: int = DEFAULT_SEED, n_events: int = 1600) -> None:
    """Generate all AQUATRACE datasets reproducibly from a fixed random seed."""
    t0 = time.perf_counter()
    ensure_directories()
    rng = np.random.default_rng(seed)

    print(f"[AQUATRACE] Starting fully SYNTHETIC dataset generation (seed={seed}, events={n_events})...")

    # Part 1: Well population
    wells_df = generate_well_population(rng, n_wells=50)
    wells_path = METADATA_DIR / "wells.csv"
    wells_df.to_csv(wells_path, index=False)
    print(f"[1/6] Wrote {len(wells_df)} synthetic wells -> {wells_path}")

    # Regional climate & independent well resting trends
    climate = simulate_regional_climate_and_trends(rng, wells_df, start_date_str=SIM_START_DATE, n_days=SIM_DAYS)

    # Scenario planning
    well_events_map, labelled_plan_df = generate_all_scenarios(
        rng, wells_df, climate, total_labelled_events=n_events
    )
    print(f"[2/6] Planned {len(labelled_plan_df)} labelled events across 8 scenario classes.")

    # Part 2: Dataset 1 (raw well monitoring time series)
    well_frames = []
    for _, wrow in wells_df.iterrows():
        wid = str(wrow["well_id"])
        w_df = simulate_single_well_timeseries(
            rng=rng,
            well_row=wrow,
            climate=climate,
            well_events=well_events_map[wid],
            sim_start_utc_epoch_min=0,
        )
        well_frames.append(w_df)

    monitoring_df = pd.concat(well_frames, ignore_index=True)
    monitoring_df = monitoring_df.sort_values(["well_id", "timestamp"]).reset_index(drop=True)
    mon_path = RAW_DIR / "well_monitoring.csv"
    monitoring_df.to_csv(mon_path, index=False)
    print(f"[3/6] Wrote {len(monitoring_df):,} raw monitoring rows -> {mon_path}")

    # Part 3: Dataset 2 (daily behavioral fingerprint features derived strictly from Dataset 1)
    fingerprint_df = build_well_fingerprint_dataset(monitoring_df)
    fp_path = PROCESSED_DIR / "well_fingerprint.csv"
    fingerprint_df.to_csv(fp_path, index=False)
    print(f"[4/6] Wrote {len(fingerprint_df):,} daily fingerprint rows -> {fp_path}")

    # Part 4: Dataset 3 (seasonal & regional groundwater context)
    seasonal_df = build_seasonal_groundwater_dataset(monitoring_df, fingerprint_df, wells_df)
    seas_path = PROCESSED_DIR / "seasonal_groundwater.csv"
    seasonal_df.to_csv(seas_path, index=False)
    print(f"[5/6] Wrote {len(seasonal_df):,} seasonal groundwater rows -> {seas_path}")

    # Part 5: Dataset 4 (labelled extraction & recovery events derived from Dataset 1)
    events_df = build_extraction_recovery_events(monitoring_df, labelled_plan_df)
    events_path = EVENTS_DIR / "extraction_recovery_events.csv"
    events_df.to_csv(events_path, index=False)
    print(f"[6/6] Wrote {len(events_df):,} extraction/recovery events -> {events_path}")

    # Dataset dictionary
    dict_df = build_dataset_dictionary()
    dict_path = METADATA_DIR / "dataset_dictionary.csv"
    dict_df.to_csv(dict_path, index=False)
    print(f"[Dictionary] Wrote {len(dict_df)} column definitions -> {dict_path}")

    elapsed = time.perf_counter() - t0
    print(f"[AQUATRACE] Dataset generation completed in {elapsed:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic AQUATRACE datasets.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for reproducibility.")
    parser.add_argument("--n-events", type=int, default=1600, help="Number of labelled events to generate.")
    args = parser.parse_args()
    run_generation(seed=args.seed, n_events=args.n_events)


if __name__ == "__main__":
    main()
