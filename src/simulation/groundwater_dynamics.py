"""AQUATRACE synthetic groundwater dynamics and borewell population simulator.

Each borewell is modelled as an independent groundwater source (no physical pipes
or connected chambers between wells). Wells in the same synthetic region share
correlated seasonal climate and regional groundwater trends, while local
pumping drawdown, recovery, and sensor noise act independently per well.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    AQUIFER_TYPES,
    BASE_SAMPLING_INTERVAL_MIN,
    DATA_SOURCE,
    SEASONAL_PERIODS,
    SIM_DAYS,
    SIM_START_DATE,
    SYNTHETIC_REGIONS,
)


def get_seasonal_period(month: int) -> str:
    """Return plausible Telangana seasonal period for calendar month (1-12)."""
    if month in (1, 2):
        return "WINTER"
    if month in (3, 4, 5):
        return "PRE_MONSOON"
    if month in (6, 7, 8, 9):
        return "SOUTHWEST_MONSOON"
    return "POST_MONSOON"


def generate_well_population(rng: np.random.Generator, n_wells: int = 50) -> pd.DataFrame:
    """Generate 50 independent synthetic registered borewells across 5 Telangana regions."""
    region_ids = list(SYNTHETIC_REGIONS.keys())
    aquifer_names = list(AQUIFER_TYPES.keys())
    aquifer_probs = np.array([AQUIFER_TYPES[k]["prob"] for k in aquifer_names])
    aquifer_probs /= aquifer_probs.sum()

    wells_per_region = n_wells // len(region_ids)
    remainder = n_wells % len(region_ids)

    assigned_regions: List[str] = []
    for idx, reg in enumerate(region_ids):
        count = wells_per_region + (1 if idx < remainder else 0)
        assigned_regions.extend([reg] * count)

    rows = []
    base_install = dt.date(2018, 1, 15)

    for i in range(n_wells):
        well_id = f"AQW-{i + 1:03d}"
        region_id = assigned_regions[i]
        reg_cfg = SYNTHETIC_REGIONS[region_id]

        # Synthetic jittered coordinates within ~0.35 deg around synthetic regional centroid
        lat = round(float(reg_cfg["lat_center"] + rng.uniform(-0.32, 0.32)), 5)
        lon = round(float(reg_cfg["lon_center"] + rng.uniform(-0.35, 0.35)), 5)

        aquifer_type = str(rng.choice(aquifer_names, p=aquifer_probs))
        aq_cfg = AQUIFER_TYPES[aquifer_type]

        # Diverse baseline resting depth, shifted by region + individual well variation
        base_min, base_max = aq_cfg["base_depth_range"]
        baseline_depth = float(
            np.clip(
                rng.uniform(base_min, base_max) + reg_cfg["baseline_depth_offset_m"] + rng.normal(0.0, 1.8),
                7.5,
                46.0,
            )
        )

        # Well physical bottom safely below seasonal lows and maximum drawdown
        extra_min, extra_max = aq_cfg["well_depth_extra"]
        well_depth = float(round(baseline_depth + rng.uniform(extra_min, extra_max), 1))

        dd_min = float(round(rng.uniform(*aq_cfg["drawdown_min_range"]), 2))
        dd_span = float(round(rng.uniform(*aq_cfg["drawdown_span_range"]), 2))
        dd_max = float(round(dd_min + dd_span, 2))
        normal_drawdown_range_m = f"{dd_min:.2f}-{dd_max:.2f}"

        typical_recovery_rate = float(round(rng.uniform(*aq_cfg["recovery_rate_range"]), 2))
        normal_pump_duration_min = int(rng.integers(45, 145))
        typical_daily_sessions = float(round(rng.uniform(1.2, 2.8), 1))

        flow_lpm = float(round(rng.uniform(*aq_cfg["flow_lpm_range"]), 1))
        # Daily authorized extraction limit aligned loosely with normal sessions * duration * flow
        typical_daily_vol = typical_daily_sessions * normal_pump_duration_min * flow_lpm
        auth_multiplier = float(rng.uniform(1.08, 1.38))
        authorized_daily_limit = float(round(typical_daily_vol * auth_multiplier, -2))

        # Nominal motor current depends on lifting head + pump capacity (6.5 to 15.5 A)
        nominal_current = float(
            round(
                np.clip(6.2 + 0.09 * baseline_depth + 0.028 * flow_lpm + rng.normal(0.0, 0.45), 6.0, 16.5),
                2,
            )
        )

        install_offset_days = int(rng.integers(0, 2000))
        install_date = (base_install + dt.timedelta(days=install_offset_days)).isoformat()

        recharge_lag_days = int(rng.integers(*aq_cfg["recharge_lag_days"]))
        # ~72% of registered borewells have an active inline flow meter; others lack one
        has_flow_meter = bool(rng.random() < 0.72)

        rows.append(
            {
                "well_id": well_id,
                "region_id": region_id,
                "latitude": lat,
                "longitude": lon,
                "coordinate_type": "SYNTHETIC_APPROXIMATE",
                "baseline_resting_water_depth_m": round(baseline_depth, 2),
                "aquifer_type": aquifer_type,
                "well_depth_m": well_depth,
                "normal_drawdown_range_m": normal_drawdown_range_m,
                "normal_drawdown_min_m": dd_min,
                "normal_drawdown_max_m": dd_max,
                "typical_recovery_rate_m_per_hour": typical_recovery_rate,
                "normal_pump_duration_min": normal_pump_duration_min,
                "typical_daily_pumping_sessions": typical_daily_sessions,
                "authorized_daily_extraction_limit_litres": authorized_daily_limit,
                "installation_date": install_date,
                "sensor_sampling_interval_min": BASE_SAMPLING_INTERVAL_MIN,
                "nominal_pump_current_a": nominal_current,
                "nominal_flow_rate_lpm": flow_lpm,
                "has_flow_meter": has_flow_meter,
                "recharge_lag_days": recharge_lag_days,
                "data_source": DATA_SOURCE,
            }
        )

    return pd.DataFrame(rows)


def _gamma_lag_kernel(lag_peak_days: int, length: int = 75) -> np.ndarray:
    """Create normalized asymmetric infiltration impulse kernel with zero day-0 response."""
    t = np.arange(length, dtype=float)
    # Zero instantaneous day-0 recharge: shift by 1 day and use shape k=3
    k = 3.2
    theta = max(2.0, lag_peak_days / (k - 1.0))
    weights = np.zeros(length, dtype=float)
    pos = t >= 1.0
    x = t[pos] - 1.0
    weights[pos] = (x ** (k - 1.0)) * np.exp(-x / theta)
    total = weights.sum()
    return weights / total if total > 0 else weights


def simulate_regional_climate_and_trends(
    rng: np.random.Generator,
    wells_df: pd.DataFrame,
    start_date_str: str = SIM_START_DATE,
    n_days: int = SIM_DAYS,
) -> Dict[str, object]:
    """Simulate daily regional rainfall, regional decline episodes, and lagged groundwater trends.

    Includes a 60-day spin-up prior to `start_date_str` so lagged post-monsoon
    recharge behaves smoothly from day 0 without edge artifacts.
    """
    spinup_days = 60
    total_days = spinup_days + n_days
    start_date = dt.date.fromisoformat(start_date_str)
    all_dates = [start_date - dt.timedelta(days=spinup_days - d) for d in range(total_days)]
    sim_dates = all_dates[spinup_days:]

    regions = list(SYNTHETIC_REGIONS.keys())
    # Explicit regional seasonal decline windows (day indices in [0, n_days))
    # Represents localized multi-week regional drought / excess agricultural extraction stress
    regional_decline_windows: Dict[str, List[Tuple[int, int, float]]] = {
        "TG_REG_SOUTH": [(102, 150, 2.85), (255, 290, 1.75)],
        "TG_REG_WEST": [(120, 160, 2.30), (205, 245, 2.10)],
        "TG_REG_CENTRAL": [(110, 148, 2.20), (295, 340, 2.45)],
        "TG_REG_NORTH": [(130, 162, 1.95), (305, 345, 1.65)],
        "TG_REG_EAST": [(115, 145, 1.85), (285, 325, 1.90)],
    }

    region_daily_rain: Dict[str, np.ndarray] = {}
    region_trend_m: Dict[str, np.ndarray] = {}
    region_decline_stress_m: Dict[str, np.ndarray] = {}

    # Shared macro-synoptic monsoon wave across Telangana
    macro_wave = np.zeros(total_days, dtype=float)
    for d_idx, cur_date in enumerate(all_dates):
        m = cur_date.month
        if m in (6, 7, 8, 9):
            base_prob = 0.42
        elif m in (10, 11):
            base_prob = 0.16
        elif m in (3, 4, 5):
            base_prob = 0.08
        else:
            base_prob = 0.03
        if rng.random() < base_prob:
            macro_wave[d_idx] = rng.gamma(shape=1.5, scale=12.0)

    for reg in regions:
        cfg = SYNTHETIC_REGIONS[reg]
        rain = np.zeros(total_days, dtype=float)
        for d_idx, cur_date in enumerate(all_dates):
            m = cur_date.month
            if m in (6, 7, 8, 9):
                local_prob, scale = 0.34, 16.0
            elif m in (10, 11):
                local_prob, scale = 0.13, 12.0
            elif m in (3, 4, 5):
                local_prob, scale = 0.06, 8.5
            else:
                local_prob, scale = 0.02, 5.0

            synoptic_part = macro_wave[d_idx] * rng.uniform(0.35, 1.35)
            local_part = rng.gamma(shape=1.2, scale=scale) if rng.random() < local_prob else 0.0
            rain[d_idx] = max(0.0, (0.55 * synoptic_part + 0.65 * local_part) * cfg["annual_rain_factor"])

        # Smooth seasonal decline stress pulse in sim window
        stress_full = np.zeros(total_days, dtype=float)
        for s_day, e_day, peak_m in regional_decline_windows[reg]:
            s_idx = spinup_days + s_day
            e_idx = spinup_days + e_day
            width = max(1, e_idx - s_idx)
            pulse = np.sin(np.linspace(0.0, np.pi, width)) ** 1.3
            stress_full[s_idx:e_idx] += peak_m * pulse
            # Slight persistence tail after peak stress before recharge catches up
            tail_len = min(20, total_days - e_idx)
            if tail_len > 0:
                stress_full[e_idx : e_idx + tail_len] += 0.35 * peak_m * np.exp(-np.arange(tail_len) / 7.0)

        # Suppress rainfall slightly during active regional drought stress windows
        stress_mask = stress_full > 0.6
        rain[stress_mask] *= 0.25

        # Lagged recharge convolution
        kernel = _gamma_lag_kernel(lag_peak_days=22, length=75)
        lagged_rain = np.convolve(rain, kernel, mode="full")[:total_days]

        # Seasonal evapotranspiration / background regional pumping curve (positive = deeper water)
        day_of_year = np.array([d.timetuple().tm_yday for d in all_dates], dtype=float)
        # Peaks deep around day 145 (late May), shallowest around day 295 (late Oct)
        et_curve = cfg["seasonal_amplitude_m"] * 0.55 * np.sin(2.0 * np.pi * (day_of_year - 60.0) / 365.0)
        recharge_offset = -0.26 * lagged_rain + 1.15  # centered roughly around zero net

        raw_trend = et_curve + recharge_offset + stress_full
        # Center baseline around Jan 1 level so day 0 sits near 0 offset
        raw_trend = raw_trend - raw_trend[spinup_days]

        region_daily_rain[reg] = np.round(rain[spinup_days:], 2)
        region_trend_m[reg] = np.round(raw_trend[spinup_days:], 4)
        region_decline_stress_m[reg] = np.round(stress_full[spinup_days:], 4)

    # Independent per-well daily rainfall (local gauge variance) and independent local groundwater drift
    well_daily_rain: Dict[str, np.ndarray] = {}
    well_daily_resting_m: Dict[str, np.ndarray] = {}
    well_local_anomaly_stress_m: Dict[str, np.ndarray] = {}

    for _, wrow in wells_df.iterrows():
        wid = wrow["well_id"]
        reg = wrow["region_id"]
        base_depth = float(wrow["baseline_resting_water_depth_m"])
        lag_days = int(wrow["recharge_lag_days"])
        reg_rain = region_daily_rain[reg]

        # Well-specific local rainfall (correlated with region, +/- 25% spatial variability)
        rain_noise = np.where(reg_rain > 0.1, rng.uniform(0.72, 1.28, size=n_days), 0.0)
        occasional_local = np.where(rng.random(n_days) < 0.012, rng.uniform(1.0, 6.0, size=n_days), 0.0)
        w_rain = np.round(reg_rain * rain_noise + occasional_local, 2)
        well_daily_rain[wid] = w_rain

        # Well-specific aquifer lag adjustment relative to regional trend
        w_kernel = _gamma_lag_kernel(lag_peak_days=lag_days, length=60)
        local_rain_pad = np.concatenate([np.full(59, w_rain[:15].mean()), w_rain])
        local_recharge = np.convolve(local_rain_pad, w_kernel, mode="full")[59 : 59 + n_days]
        local_recharge -= local_recharge[0]

        # Independent AR(1) local storage fluctuation
        ar_drift = np.zeros(n_days, dtype=float)
        for d in range(1, n_days):
            ar_drift[d] = 0.94 * ar_drift[d - 1] + rng.normal(0.0, 0.08)

        # Well sensitivity to regional trend (0.75x to 1.25x)
        reg_sensitivity = float(rng.uniform(0.78, 1.22))
        local_anom = np.zeros(n_days, dtype=float)
        # Inject 1 localized multi-day depletion episode on ~36% of wells outside regional decline windows
        if rng.random() < 0.36:
            reg_stress = region_decline_stress_m[reg]
            calm_days = np.where((reg_stress < 0.25) & (np.arange(n_days) > 25) & (np.arange(n_days) < n_days - 25))[0]
            if len(calm_days) > 15:
                center_d = int(rng.choice(calm_days))
                half_w = int(rng.integers(3, 7))
                s_loc = max(0, center_d - half_w)
                e_loc = min(n_days, center_d + half_w + 1)
                peak_loc = float(rng.uniform(1.45, 2.65))
                local_anom[s_loc:e_loc] = peak_loc * np.sin(np.linspace(0.0, np.pi, e_loc - s_loc)) ** 1.1

        resting_series = (
            base_depth
            + reg_sensitivity * region_trend_m[reg]
            - 0.06 * local_recharge
            + ar_drift
            + local_anom
        )
        # Keep physically valid resting level
        resting_series = np.clip(resting_series, 1.5, float(wrow["well_depth_m"]) - 12.0)
        well_daily_resting_m[wid] = resting_series
        well_local_anomaly_stress_m[wid] = np.round(local_anom, 4)

    return {
        "dates": sim_dates,
        "seasonal_periods": [get_seasonal_period(d.month) for d in sim_dates],
        "region_daily_rain": region_daily_rain,
        "region_trend_m": region_trend_m,
        "region_decline_stress_m": region_decline_stress_m,
        "regional_decline_windows": regional_decline_windows,
        "well_daily_rain": well_daily_rain,
        "well_daily_resting_m": well_daily_resting_m,
        "well_local_anomaly_stress_m": well_local_anomaly_stress_m,
    }


def simulate_single_well_timeseries(
    rng: np.random.Generator,
    well_row: pd.Series,
    climate: Dict[str, object],
    well_events: List[Dict[str, object]],
    sim_start_utc_epoch_min: int,
) -> pd.DataFrame:
    """Simulate a 12-month variable-cadence time series for one independent borewell.

    Sampling strategy:
    - 15-minute baseline grid across the entire 365-day year (35,040 timestamps).
    - 5-minute monitoring cadence around all pumping & recovery windows.
    - 1-minute high-frequency cadence for ~25% of labelled events (selected intensive
      monitoring windows) to capture sharp initial drawdown and early wellbore recovery.
    """
    wid = str(well_row["well_id"])
    reg = str(well_row["region_id"])
    well_depth = float(well_row["well_depth_m"])
    nominal_current = float(well_row["nominal_pump_current_a"])
    typical_rec_rate = float(well_row["typical_recovery_rate_m_per_hour"])

    total_minutes = SIM_DAYS * 1440
    # 1. Build merged unique timestamp array in minutes from simulation start
    base_grid = np.arange(0, total_minutes, BASE_SAMPLING_INTERVAL_MIN, dtype=np.int64)
    extra_grids: List[np.ndarray] = [base_grid]

    for ev in well_events:
        s_min = int(ev["start_min"])
        e_min = int(ev["end_min"])
        win_start = max(0, s_min - 15)
        win_end = min(total_minutes - 1, e_min + 180)
        if ev.get("is_labelled", False):
            # 5-minute monitoring during all labelled events and their recovery tails
            g5 = np.arange((win_start // 5) * 5, win_end + 1, 5, dtype=np.int64)
            extra_grids.append(g5)
            if ev.get("high_freq_1min", False):
                hf_end = min(total_minutes - 1, e_min + 90)
                g1 = np.arange(max(0, s_min - 10), hf_end + 1, 1, dtype=np.int64)
                extra_grids.append(g1)
        elif ev.get("has_5min_monitoring", False):
            g5 = np.arange((win_start // 5) * 5, min(total_minutes - 1, e_min + 90) + 1, 5, dtype=np.int64)
            extra_grids.append(g5)

    t_min = np.unique(np.concatenate(extra_grids))
    t_min = t_min[(t_min >= 0) & (t_min < total_minutes)]
    n_pts = len(t_min)

    # 2. Interpolate daily resting water level smoothly to sub-daily grid + barometric micro-cycle
    daily_resting = climate["well_daily_resting_m"][wid]
    day_centers = np.arange(SIM_DAYS, dtype=float) * 1440.0 + 720.0
    resting_interp = np.interp(t_min.astype(float), day_centers, daily_resting)
    # Tiny diurnal barometric / earth-tide fluctuation (~0.025 m amplitude)
    diurnal = 0.025 * np.sin(2.0 * np.pi * (t_min % 1440) / 1440.0 + rng.uniform(0, 2 * np.pi))
    water_level = resting_interp + diurnal

    # 3. Allocate arrays for pump state, current, scenario assignment, and sensor status
    pump_on = np.zeros(n_pts, dtype=bool)
    true_pump_on = np.zeros(n_pts, dtype=bool)
    scenario_ids = np.full(n_pts, "BASELINE_NORMAL", dtype=object)
    sensor_status = np.full(n_pts, "OK", dtype=object)
    current_a = rng.normal(0.05, 0.025, size=n_pts)
    current_a = np.clip(current_a, 0.0, 0.25)

    # 4. Superpose drawdown and recovery curves for each independent event
    # Sort events chronologically so superposition and scenario tagging are deterministic
    sorted_events = sorted(well_events, key=lambda x: x["start_min"])
    total_drawdown = np.zeros(n_pts, dtype=float)

    for ev in sorted_events:
        s_min = float(ev["start_min"])
        e_min = float(ev["end_min"])
        dur_min = max(5.0, e_min - s_min)
        target_dd = float(ev["target_drawdown_m"])
        tau_draw = float(ev["tau_draw_min"])
        rec_rate_factor = float(ev["recovery_rate_factor"])
        ev_label = str(ev["event_label"])
        scn_id = str(ev["scenario_id"])
        is_labelled = bool(ev.get("is_labelled", False))

        # Index range from event start up to +720 minutes recovery tail
        idx_start = int(np.searchsorted(t_min, s_min, side="left"))
        idx_end_rec = int(np.searchsorted(t_min, e_min + 720.0, side="right"))
        if idx_start >= n_pts:
            continue

        t_slice = t_min[idx_start:idx_end_rec].astype(float)
        in_pump = (t_slice >= s_min) & (t_slice < e_min)
        in_rec = t_slice >= e_min

        # If pump is actually NOT running (dry-run / stuck ON indicator mismatch), zero physical drawdown
        if ev.get("mismatch_mode") == "STATUS_ON_NO_PUMP":
            dd_curve = np.zeros_like(t_slice)
        else:
            dd_curve = np.zeros_like(t_slice)
            # Saturating drawdown during pumping
            dt_pump = np.maximum(0.0, t_slice[in_pump] - s_min)
            # Normalize so at dt_pump == dur_min it reaches ~target_dd
            norm_factor = 1.0 - np.exp(-dur_min / tau_draw)
            norm_factor = max(norm_factor, 0.25)
            dd_end = target_dd
            dd_curve[in_pump] = target_dd * (1.0 - np.exp(-dt_pump / tau_draw)) / norm_factor

            # Double-exponential recovery after pump shutdown
            # Typical recovery time constant derived from well's typical_recovery_rate_m_per_hour
            effective_rec_rate = max(0.25, typical_rec_rate * rec_rate_factor)
            # Fast wellbore storage (~12-22 min) + slower aquifer fracture recovery
            tau_fast = np.clip(14.0 / rec_rate_factor, 8.0, 45.0)
            tau_slow = np.clip((dd_end / effective_rec_rate) * 60.0 * 0.55, 25.0, 320.0)
            dt_rec = np.maximum(0.0, t_slice[in_rec] - e_min)
            w_fast = 0.35
            dd_curve[in_rec] = dd_end * (
                w_fast * np.exp(-dt_rec / tau_fast) + (1.0 - w_fast) * np.exp(-dt_rec / tau_slow)
            )

        total_drawdown[idx_start:idx_end_rec] += dd_curve

        # Pump telemetry status & current
        idx_pump_end = int(np.searchsorted(t_min, e_min, side="left"))
        if idx_pump_end > idx_start:
            sl = slice(idx_start, idx_pump_end)
            current_mult = float(ev.get("current_multiplier", 1.0))
            if ev.get("mismatch_mode") == "STATUS_OFF_WHILE_PUMPING":
                # Telemetry says OFF, but motor is actually drawing load and pumping
                true_pump_on[sl] = True
                pump_on[sl] = False
                current_a[sl] = nominal_current * current_mult + rng.normal(0.0, 0.25, size=idx_pump_end - idx_start)
            elif ev.get("mismatch_mode") == "STATUS_ON_NO_PUMP":
                # Telemetry says ON, but motor draws ~0 A and no water is pumped
                true_pump_on[sl] = False
                pump_on[sl] = True
                current_a[sl] = rng.uniform(0.02, 0.18, size=idx_pump_end - idx_start)
            else:
                true_pump_on[sl] = True
                pump_on[sl] = True
                current_a[sl] = nominal_current * current_mult + rng.normal(0.0, 0.28, size=idx_pump_end - idx_start)

        # Tag scenario_id on the event's monitoring window (pre-start to recovery tail)
        if is_labelled:
            idx_tag_start = int(np.searchsorted(t_min, max(0.0, s_min - 15.0), side="left"))
            idx_tag_end = int(np.searchsorted(t_min, min(float(total_minutes), e_min + 180.0), side="right"))
            # Only overwrite baseline tags so overlapping events preserve earlier labelled tag if needed
            base_mask = scenario_ids[idx_tag_start:idx_tag_end] == "BASELINE_NORMAL"
            sub_tags = scenario_ids[idx_tag_start:idx_tag_end]
            sub_tags[base_mask] = scn_id
            scenario_ids[idx_tag_start:idx_tag_end] = sub_tags

            # Apply SENSOR_FAULT effects directly to water level and sensor_status
            if ev_label == "SENSOR_FAULT":
                fault_mode = ev.get("sensor_fault_mode", "SPIKE_AND_DRIFT")
                fault_start = idx_start
                fault_end = min(n_pts, idx_pump_end + int(rng.integers(4, 15)))
                if fault_end > fault_start:
                    if fault_mode == "FLATLINE":
                        stuck_val = float(water_level[max(0, fault_start - 1)])
                        total_drawdown[fault_start:fault_end] = 0.0
                        water_level[fault_start:fault_end] = stuck_val
                        sensor_status[fault_start:fault_end] = "DRIFT_SUSPECTED"
                    elif fault_mode == "DROPOUT":
                        sensor_status[fault_start:fault_end] = "MISSING_READING"
                    else:  # SPIKE_AND_DRIFT
                        spikes = rng.choice([-4.5, 5.8, -2.8, 7.2], size=fault_end - fault_start)
                        total_drawdown[fault_start:fault_end] += spikes
                        sensor_status[fault_start:fault_end] = "OUTLIER_SPIKE"

    # Combine resting level + superposed drawdown + realistic sensor measurement noise
    water_level = water_level + total_drawdown + rng.normal(0.0, 0.025, size=n_pts)

    # Enforce strict physical boundaries (never below well bottom or above ground)
    water_level = np.clip(water_level, 0.5, well_depth - 0.5)
    current_a = np.clip(current_a, 0.0, 22.0)

    # 5. Repeat daily rainfall consistently across all monitoring readings for each well-date
    daily_rain = climate["well_daily_rain"][wid]
    day_indices = np.clip(t_min // 1440, 0, len(daily_rain) - 1)
    rain_series = daily_rain[day_indices]

    # 6. Inject occasional realistic missing readings across the year (~0.9% of readings)
    n_drop_bursts = int(rng.integers(12, 24))
    for _ in range(n_drop_bursts):
        start_idx = int(rng.integers(0, max(1, n_pts - 8)))
        burst_len = int(rng.integers(1, 6))
        sensor_status[start_idx : start_idx + burst_len] = "MISSING_READING"

    # Set water_level to NaN wherever sensor_status == MISSING_READING
    water_level_out = np.round(water_level, 3).astype(float)
    water_level_out[sensor_status == "MISSING_READING"] = np.nan

    # Format timestamps in ISO 8601 (+05:30) cleanly via pandas
    base_ts = pd.Timestamp("2025-01-01T00:00:00+05:30")
    ts_series = base_ts + pd.to_timedelta(t_min, unit="m")
    ts_iso = ts_series.strftime("%Y-%m-%dT%H:%M:%S+05:30")

    pump_status_arr = np.where(pump_on, "ON", "OFF")

    df = pd.DataFrame(
        {
            "timestamp": ts_iso,
            "well_id": wid,
            "region_id": reg,
            "water_level_depth_m": water_level_out,
            "pump_status": pump_status_arr,
            "pump_current_a": np.round(current_a, 2),
            "rainfall_mm": np.round(rain_series, 2),
            "sensor_status": sensor_status,
            "scenario_id": scenario_ids,
            "data_source": DATA_SOURCE,
        }
    )
    return df
