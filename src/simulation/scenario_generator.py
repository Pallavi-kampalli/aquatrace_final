"""AQUATRACE scenario and pumping-schedule generator.

Generates both routine daily baseline pumping sessions and the labelled event
population following the illustrative class distribution in Part 6, with
realistic feature overlap, regional decline context, and independent well
behaviour.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_SOURCE,
    EVENT_CLASS_DISTRIBUTION,
    SIM_DAYS,
    SIM_START_DATE,
)


def _allocate_class_counts(total_events: int) -> Dict[str, int]:
    """Allocate exact integer event counts matching EVENT_CLASS_DISTRIBUTION."""
    counts: Dict[str, int] = {}
    allocated = 0
    items = list(EVENT_CLASS_DISTRIBUTION.items())
    for label, frac in items[:-1]:
        c = int(round(total_events * frac))
        counts[label] = c
        allocated += c
    counts[items[-1][0]] = total_events - allocated
    return counts


def _choose_start_minute_in_day(
    rng: np.random.Generator,
    day_idx: int,
    dur_min: int,
    prefer_night: bool = False,
) -> int:
    """Pick a plausible start minute within day `day_idx` avoiding midnight boundary overflow."""
    if prefer_night and rng.random() < 0.68:
        # Late-night / pre-dawn window (00:15 - 04:45)
        tod = int(rng.integers(15, 285))
    else:
        # Typical agricultural / municipal pumping windows (05:30 - 20:30)
        if rng.random() < 0.58:
            tod = int(rng.integers(330, 660))  # morning 05:30 - 11:00
        else:
            tod = int(rng.integers(900, 1230))  # afternoon/evening 15:00 - 20:30
    max_tod = max(30, 1440 - dur_min - 20)
    tod = min(tod, max_tod)
    return day_idx * 1440 + tod


def _has_conflict(occupied: List[Tuple[int, int]], start_m: int, end_m: int, buffer_m: int = 120) -> bool:
    """Return True if [start_m - buffer_m, end_m + buffer_m] overlaps existing intervals."""
    for s, e in occupied:
        if not (end_m + buffer_m <= s or start_m - buffer_m >= e):
            return True
    return False


def generate_all_scenarios(
    rng: np.random.Generator,
    wells_df: pd.DataFrame,
    climate: Dict[str, object],
    total_labelled_events: int = 1600,
) -> Tuple[Dict[str, List[Dict[str, object]]], pd.DataFrame]:
    """Plan labelled scenario events and baseline pumping sessions for all 50 wells.

    Returns:
        well_events_map: dict mapping well_id -> list of event dicts (labelled + baseline)
        labelled_plan_df: DataFrame of the 1,600 labelled event specifications
    """
    class_counts = _allocate_class_counts(total_labelled_events)
    labels_pool: List[str] = []
    for lbl, cnt in class_counts.items():
        labels_pool.extend([lbl] * cnt)
    rng.shuffle(labels_pool)

    # Identify regional decline days per region (stress > 0.70 m)
    reg_decline_days: Dict[str, np.ndarray] = {}
    for reg, stress_arr in climate["region_decline_stress_m"].items():
        days = np.where(stress_arr > 0.70)[0]
        # Keep away from last day so recovery window stays inside year
        reg_decline_days[reg] = days[days < SIM_DAYS - 2]

    well_ids = wells_df["well_id"].tolist()
    well_lookup = wells_df.set_index("well_id")
    well_events_map: Dict[str, List[Dict[str, object]]] = {w: [] for w in well_ids}
    occupied_by_well: Dict[str, List[Tuple[int, int]]] = {w: [] for w in well_ids}

    # Spread labelled events evenly across wells and chronologically across the year
    # Assign ~32 events per well, cycling through shuffled labels
    # Place REGIONAL_SEASONAL_DECLINE specifically on days inside that well's region stress window
    labelled_records: List[Dict[str, object]] = []
    start_date = dt.datetime.fromisoformat(f"{SIM_START_DATE}T00:00:00+05:30")

    # Separate regional decline events so we schedule them into active stress windows
    reg_decline_indices = [i for i, l in enumerate(labels_pool) if l == "REGIONAL_SEASONAL_DECLINE"]
    other_indices = [i for i, l in enumerate(labels_pool) if l != "REGIONAL_SEASONAL_DECLINE"]

    event_counter = 1

    # Helper to instantiate one labelled event
    def _create_labelled_event(wid: str, label: str, preferred_day: int) -> Dict[str, object]:
        nonlocal event_counter
        w = well_lookup.loc[wid]
        reg = str(w["region_id"])
        dd_min = float(w["normal_drawdown_min_m"])
        dd_max = float(w["normal_drawdown_max_m"])
        dd_mid = 0.5 * (dd_min + dd_max)
        norm_dur = int(w["normal_pump_duration_min"])
        flow_lpm = float(w["nominal_flow_rate_lpm"])
        auth_daily = float(w["authorized_daily_extraction_limit_litres"])
        typ_sessions = max(1.0, float(w["typical_daily_pumping_sessions"]))
        well_has_meter = bool(w["has_flow_meter"])

        # Defaults (overridden per scenario with realistic overlap)
        dur_mult = float(rng.uniform(0.80, 1.15))
        dd_mult = float(rng.uniform(0.85, 1.12))
        rec_factor = float(rng.uniform(0.85, 1.18))
        tau_draw_min = float(rng.uniform(18.0, 34.0))
        current_mult = float(rng.uniform(0.96, 1.04))
        auth_status = "AUTHORIZED"
        prefer_night = False
        mismatch_mode = None
        sensor_fault_mode = None
        flow_mult = float(rng.uniform(0.94, 1.06))
        meter_present = well_has_meter and (rng.random() < 0.94)

        if label == "NORMAL_AUTHORIZED":
            dur_mult = float(rng.uniform(0.75, 1.16))
            dd_mult = float(rng.uniform(0.82, 1.14))
            rec_factor = float(rng.uniform(0.86, 1.18))

        elif label == "EXCESS_AUTHORIZED":
            # Overlaps slightly with upper tail of normal & lower tail of rapid drawdown
            dur_mult = float(rng.uniform(1.18, 1.92))
            dd_mult = float(rng.uniform(1.05, 1.52))
            rec_factor = float(rng.uniform(0.78, 1.08))
            flow_mult = float(rng.uniform(1.02, 1.18))
            current_mult = float(rng.uniform(1.02, 1.10))

        elif label == "SUSPICIOUS_UNVERIFIED":
            auth_status = "UNVERIFIED"
            prefer_night = True
            dur_mult = float(rng.uniform(0.92, 1.75))
            dd_mult = float(rng.uniform(0.95, 1.55))
            rec_factor = float(rng.uniform(0.76, 1.12))
            flow_mult = float(rng.uniform(1.00, 1.24))
            current_mult = float(rng.uniform(1.00, 1.12))
            # Unverified pumping often lacks flow meter telemetry
            meter_present = well_has_meter and (rng.random() < 0.42)

        elif label == "REGIONAL_SEASONAL_DECLINE":
            # Normal/slightly stressed pumping during regional water-table depression
            dur_mult = float(rng.uniform(0.88, 1.28))
            dd_mult = float(rng.uniform(0.96, 1.32))
            rec_factor = float(rng.uniform(0.72, 1.02))
            current_mult = float(rng.uniform(1.01, 1.08))

        elif label == "RAPID_DRAWDOWN":
            auth_status = "AUTHORIZED" if rng.random() < 0.72 else "UNVERIFIED"
            dur_mult = float(rng.uniform(0.72, 1.22))
            dd_mult = float(rng.uniform(1.26, 1.82))
            tau_draw_min = float(rng.uniform(8.0, 16.0))
            rec_factor = float(rng.uniform(0.80, 1.14))
            flow_mult = float(rng.uniform(1.14, 1.38))
            current_mult = float(rng.uniform(1.06, 1.16))

        elif label == "SLOW_RECOVERY":
            auth_status = "AUTHORIZED" if rng.random() < 0.80 else "UNVERIFIED"
            dur_mult = float(rng.uniform(0.88, 1.25))
            dd_mult = float(rng.uniform(0.92, 1.34))
            rec_factor = float(rng.uniform(0.32, 0.58))

        elif label == "SENSOR_FAULT":
            sensor_fault_mode = str(rng.choice(["SPIKE_AND_DRIFT", "FLATLINE", "DROPOUT"], p=[0.45, 0.30, 0.25]))
            dur_mult = float(rng.uniform(0.80, 1.18))
            dd_mult = float(rng.uniform(0.85, 1.15))
            meter_present = well_has_meter and (rng.random() < 0.65)

        elif label == "PUMP_STATUS_MISMATCH":
            auth_status = "AUTHORIZED" if rng.random() < 0.55 else "UNVERIFIED"
            mismatch_mode = str(rng.choice(["STATUS_OFF_WHILE_PUMPING", "STATUS_ON_NO_PUMP"], p=[0.60, 0.40]))
            dur_mult = float(rng.uniform(0.80, 1.28))
            dd_mult = float(rng.uniform(0.88, 1.25))
            if mismatch_mode == "STATUS_ON_NO_PUMP":
                meter_present = False

        dur_min = int(np.clip(round(norm_dur * dur_mult), 30, 260))
        target_dd = float(np.clip(dd_mid * dd_mult, 1.5, float(w["well_depth_m"]) - float(w["baseline_resting_water_depth_m"]) - 8.0))

        # Find non-conflicting start time near preferred_day
        day_try = int(np.clip(preferred_day, 1, SIM_DAYS - 2))
        chosen_start = None
        for offset in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5]:
            d_cand = int(np.clip(day_try + offset, 1, SIM_DAYS - 2))
            for _ in range(8):
                s_cand = _choose_start_minute_in_day(rng, d_cand, dur_min, prefer_night=prefer_night)
                e_cand = s_cand + dur_min
                if not _has_conflict(occupied_by_well[wid], s_cand, e_cand, buffer_m=210):
                    chosen_start = s_cand
                    break
            if chosen_start is not None:
                break

        if chosen_start is None:
            chosen_start = _choose_start_minute_in_day(rng, day_try, dur_min, prefer_night=prefer_night)

        end_min = chosen_start + dur_min
        occupied_by_well[wid].append((chosen_start, end_min))

        scn_id = f"SCN_2025_{event_counter:04d}"
        ev_id = f"EVT_2025_{event_counter:04d}"
        event_counter += 1

        # Authorized per-event share vs actual simulated metered volume
        auth_event_vol = round(auth_daily / typ_sessions, 1)
        if meter_present and mismatch_mode != "STATUS_ON_NO_PUMP":
            actual_vol = round(dur_min * flow_lpm * flow_mult * float(rng.uniform(0.96, 1.04)), 1)
        else:
            actual_vol = np.nan

        # Ensure high-frequency 1-min telemetry on ~24% of labelled events across all classes
        high_freq = bool(rng.random() < 0.24)

        ev_start_ts = (start_date + dt.timedelta(minutes=int(chosen_start))).isoformat()
        ev_end_ts = (start_date + dt.timedelta(minutes=int(end_min))).isoformat()

        ev_dict = {
            "event_id": ev_id,
            "scenario_id": scn_id,
            "well_id": wid,
            "region_id": reg,
            "event_start_time": ev_start_ts,
            "event_end_time": ev_end_ts,
            "start_min": int(chosen_start),
            "end_min": int(end_min),
            "pump_duration_min": dur_min,
            "target_drawdown_m": round(target_dd, 3),
            "tau_draw_min": round(tau_draw_min, 2),
            "recovery_rate_factor": round(rec_factor, 3),
            "current_multiplier": round(current_mult, 3),
            "authorized_volume_litres": auth_event_vol,
            "actual_volume_litres": actual_vol,
            "extraction_authorization_status": auth_status,
            "event_label": label,
            "mismatch_mode": mismatch_mode,
            "sensor_fault_mode": sensor_fault_mode,
            "is_labelled": True,
            "high_freq_1min": high_freq,
            "data_source": DATA_SOURCE,
        }
        well_events_map[wid].append(ev_dict)
        labelled_records.append(ev_dict)
        return ev_dict

    # 1. Schedule REGIONAL_SEASONAL_DECLINE events inside regional stress days
    for idx_pos, _ in enumerate(reg_decline_indices):
        wid = well_ids[idx_pos % len(well_ids)]
        reg = str(well_lookup.loc[wid, "region_id"])
        valid_days = reg_decline_days[reg]
        pref_day = int(rng.choice(valid_days))
        _create_labelled_event(wid, "REGIONAL_SEASONAL_DECLINE", pref_day)

    # 2. Schedule remaining labelled events evenly across wells & all 365 days
    n_other = len(other_indices)
    for k, pool_idx in enumerate(other_indices):
        wid = well_ids[k % len(well_ids)]
        label = labels_pool[pool_idx]
        # Stratified across year so train, val, and test each receive balanced coverage
        band_day = int(((k // len(well_ids)) + rng.uniform(0.15, 0.85)) / max(1, (n_other // len(well_ids))) * (SIM_DAYS - 4)) + 2
        _create_labelled_event(wid, label, band_day)

    # 3. Fill routine baseline pumping sessions across the 365 days for every well
    base_counter = 1
    for wid in well_ids:
        w = well_lookup.loc[wid]
        reg = str(w["region_id"])
        dd_min = float(w["normal_drawdown_min_m"])
        dd_max = float(w["normal_drawdown_max_m"])
        dd_mid = 0.5 * (dd_min + dd_max)
        norm_dur = int(w["normal_pump_duration_min"])
        typ_sessions = float(w["typical_daily_pumping_sessions"])

        for day_idx in range(SIM_DAYS):
            # ~18% pure rest days where pump remains OFF all day
            if rng.random() < 0.18:
                continue

            # Sample number of routine sessions around typical_daily_pumping_sessions
            n_sess = int(np.clip(rng.poisson(typ_sessions), 1, 3))
            for _ in range(n_sess):
                dur_min = int(np.clip(round(norm_dur * rng.uniform(0.75, 1.15)), 30, 175))
                s_cand = _choose_start_minute_in_day(rng, day_idx, dur_min, prefer_night=False)
                e_cand = s_cand + dur_min
                if e_cand >= SIM_DAYS * 1440 - 30:
                    continue
                if _has_conflict(occupied_by_well[wid], s_cand, e_cand, buffer_m=150):
                    continue
                occupied_by_well[wid].append((s_cand, e_cand))
                target_dd = float(dd_mid * rng.uniform(0.80, 1.12))
                # ~6% of routine baseline sessions get 5-min monitoring cadence
                has_5min = bool(rng.random() < 0.06)
                well_events_map[wid].append(
                    {
                        "event_id": f"BASE_{base_counter:06d}",
                        "scenario_id": "BASELINE_NORMAL",
                        "well_id": wid,
                        "region_id": reg,
                        "start_min": int(s_cand),
                        "end_min": int(e_cand),
                        "pump_duration_min": dur_min,
                        "target_drawdown_m": round(target_dd, 3),
                        "tau_draw_min": round(float(rng.uniform(18.0, 32.0)), 2),
                        "recovery_rate_factor": round(float(rng.uniform(0.88, 1.15)), 3),
                        "current_multiplier": round(float(rng.uniform(0.97, 1.03)), 3),
                        "event_label": "BASELINE_NORMAL",
                        "mismatch_mode": None,
                        "sensor_fault_mode": None,
                        "is_labelled": False,
                        "has_5min_monitoring": has_5min,
                        "high_freq_1min": False,
                    }
                )
                base_counter += 1

    labelled_plan_df = pd.DataFrame(labelled_records).sort_values(["event_start_time", "well_id"]).reset_index(drop=True)
    return well_events_map, labelled_plan_df
