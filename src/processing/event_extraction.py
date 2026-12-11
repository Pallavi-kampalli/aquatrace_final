"""Compute Dataset 4 (extraction_recovery_events.csv) from raw monitoring data.

For each planned scenario event, physical drawdown, drawdown rate, pre-pumping
resting level, recovery rate, and 90% recovery time are extracted directly from
Dataset 1 (`well_monitoring.csv`) so event metrics strictly agree with the
underlying time series.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import DATA_SOURCE, RECOVERY_THRESHOLD_FRACTION


def build_extraction_recovery_events(
    monitoring_df: pd.DataFrame,
    labelled_plan_df: pd.DataFrame,
) -> pd.DataFrame:
    """Derive Dataset 4 (`extraction_recovery_events.csv`) from Dataset 1 + scenario plan."""
    origin_ts = pd.Timestamp("2025-01-01T00:00:00+05:30")
    # Group monitoring rows by well_id once for O(1) lookup per event
    mon_by_well: Dict[str, Dict[str, np.ndarray]] = {}
    for wid, wdf in monitoring_df.groupby("well_id", sort=False):
        wdf = wdf.sort_values("timestamp")
        t_min = ((pd.to_datetime(wdf["timestamp"]) - origin_ts).dt.total_seconds() / 60.0).to_numpy(dtype=float)
        wl = wdf["water_level_depth_m"].to_numpy(dtype=float)
        is_ok = (wdf["sensor_status"] == "OK").to_numpy() & (~np.isnan(wl))
        is_off_idle = (wdf["pump_status"] == "OFF").to_numpy() & (wdf["pump_current_a"].to_numpy(dtype=float) < 1.0)
        mon_by_well[str(wid)] = {
            "t_min": t_min,
            "wl": wl,
            "is_ok": is_ok,
            "is_off_idle": is_off_idle,
        }

    plan_df = labelled_plan_df.copy()
    plan_df["start_min_abs"] = (pd.to_datetime(plan_df["event_start_time"]) - origin_ts).dt.total_seconds() / 60.0
    plan_df["end_min_abs"] = (pd.to_datetime(plan_df["event_end_time"]) - origin_ts).dt.total_seconds() / 60.0

    # Precompute next event start per well so recovery window never crosses into next pumping
    plan_df = plan_df.sort_values(["well_id", "start_min_abs"]).reset_index(drop=True)
    next_start_map: Dict[str, float] = {}
    for wid, g in plan_df.groupby("well_id", sort=False):
        starts = g["start_min_abs"].to_numpy()
        eids = g["event_id"].to_numpy()
        for idx in range(len(eids)):
            next_start_map[str(eids[idx])] = float(starts[idx + 1]) if idx + 1 < len(starts) else np.inf

    records: List[Dict[str, object]] = []
    for _, row in plan_df.iterrows():
        wid = str(row["well_id"])
        eid = str(row["event_id"])
        s_min = float(row["start_min_abs"])
        e_min = float(row["end_min_abs"])
        dur_min = float(round(e_min - s_min, 1))
        wdata = mon_by_well[wid]
        t_arr = wdata["t_min"]
        wl_arr = wdata["wl"]
        ok_arr = wdata["is_ok"]
        idle_arr = wdata["is_off_idle"]

        # Pre-pumping resting level: valid idle readings in [s_min - 60, s_min)
        pre_mask = (t_arr >= s_min - 60.0) & (t_arr < s_min) & ok_arr & idle_arr
        if pre_mask.sum() < 2:
            pre_mask = (t_arr >= s_min - 180.0) & (t_arr < s_min) & ok_arr & idle_arr

        pump_mask = (t_arr >= s_min) & (t_arr <= e_min) & ok_arr
        # Total points in pumping window (for degraded sensor detection)
        pump_total_cnt = int(np.sum((t_arr >= s_min) & (t_arr <= e_min)))

        pre_rest = np.nan
        max_dd = np.nan
        dd_rate = np.nan
        rec_rate = np.nan
        rec_time = np.nan

        if pre_mask.sum() >= 1 and pump_mask.sum() >= 2 and (pump_mask.sum() / max(1, pump_total_cnt)) >= 0.45:
            pre_rest = float(np.median(wl_arr[pre_mask]))
            max_pump_wl = float(np.max(wl_arr[pump_mask]))
            max_dd = max(0.0, max_pump_wl - pre_rest)
            dd_rate = max_dd / max(1e-6, dur_min / 60.0)

            # Recovery window: after pump stops until next pumping event or +420 min
            # Also exclude any later baseline pumping (where idle_arr becomes False)
            next_ev_start = next_start_map[eid]
            rec_horizon = min(next_ev_start, e_min + 420.0)
            post_slice = (t_arr >= e_min) & (t_arr < rec_horizon)
            post_idx = np.where(post_slice)[0]
            # Stop recovery window if another pumping session begins (pump turns active again)
            active_again = np.where(~idle_arr[post_idx])[0]
            if len(active_again) > 0:
                cutoff = int(active_again[0])
                post_idx = post_idx[:cutoff]

            post_ok_idx = post_idx[ok_arr[post_idx]]

            if max_dd < 0.25:
                event_quality = "NO_DRAWDOWN_DETECTED"
            elif len(post_ok_idx) >= 2:
                rec_t = t_arr[post_ok_idx]
                rec_wl = wl_arr[post_ok_idx]
                depth_at_stop = max_pump_wl if (rec_t[0] - e_min > 10.0) else float(rec_wl[0])
                target_wl = pre_rest + (1.0 - RECOVERY_THRESHOLD_FRACTION) * max_dd

                hit_positions = np.where(rec_wl <= target_wl)[0]
                if len(hit_positions) > 0:
                    h = int(hit_positions[0])
                    dt_rec = max(1.0, float(rec_t[h] - e_min))
                    rec_time = dt_rec
                    rec_rate = max(0.0, (depth_at_stop - float(rec_wl[h])) / (dt_rec / 60.0))
                    event_quality = "COMPLETE"
                else:
                    # Censored: recovery did not reach 90% before horizon / next session
                    dt_obs = float(rec_t[-1] - e_min)
                    if dt_obs >= 30.0:
                        drop = max(0.0, depth_at_stop - float(rec_wl[-1]))
                        rec_rate = drop / (dt_obs / 60.0)
                    event_quality = "PARTIAL_RECOVERY_CENSORED"
            else:
                event_quality = "PARTIAL_RECOVERY_CENSORED"
        else:
            event_quality = "DEGRADED_SENSOR"

        records.append(
            {
                "event_id": eid,
                "scenario_id": str(row["scenario_id"]),
                "well_id": wid,
                "region_id": str(row["region_id"]),
                "event_start_time": str(row["event_start_time"]),
                "event_end_time": str(row["event_end_time"]),
                "pump_duration_min": dur_min,
                "authorized_volume_litres": float(row["authorized_volume_litres"]),
                "actual_volume_litres": (
                    float(row["actual_volume_litres"]) if pd.notna(row["actual_volume_litres"]) else np.nan
                ),
                "extraction_authorization_status": str(row["extraction_authorization_status"]),
                "event_label": str(row["event_label"]),
                "pre_pumping_resting_level_m": round(pre_rest, 3) if not np.isnan(pre_rest) else np.nan,
                "maximum_drawdown_m": round(max_dd, 3) if not np.isnan(max_dd) else np.nan,
                "drawdown_rate_m_per_hour": round(dd_rate, 3) if not np.isnan(dd_rate) else np.nan,
                "recovery_rate_m_per_hour": round(rec_rate, 3) if not np.isnan(rec_rate) else np.nan,
                "recovery_time_min": round(rec_time, 1) if not np.isnan(rec_time) else np.nan,
                "recovery_threshold_fraction": RECOVERY_THRESHOLD_FRACTION,
                "event_quality": event_quality,
                "data_source": DATA_SOURCE,
            }
        )

    out_df = pd.DataFrame(records).sort_values(["event_start_time", "well_id"]).reset_index(drop=True)
    return out_df
