"""Compute Dataset 2 (well_fingerprint.csv) strictly from Dataset 1 (well_monitoring.csv).

No fingerprint feature is invented randomly; every daily metric is derived from
the raw time series of pump status transitions, motor current, and valid water-
level observations. Missing or unobservable metrics remain null (NaN).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import DATA_SOURCE, RECOVERY_THRESHOLD_FRACTION, TRAIN_END_DATE


def _compute_well_daily_fingerprints(wdf: pd.DataFrame) -> pd.DataFrame:
    """Derive daily behavioral fingerprint features for a single independent well."""
    wdf = wdf.sort_values("timestamp").reset_index(drop=True)
    wid = str(wdf["well_id"].iloc[0])

    ts = pd.to_datetime(wdf["timestamp"])
    t_min = ((ts - ts.iloc[0]).dt.total_seconds() / 60.0).to_numpy(dtype=float)
    dates = ts.dt.strftime("%Y-%m-%d").to_numpy()
    unique_dates = pd.unique(dates)

    wl = wdf["water_level_depth_m"].to_numpy(dtype=float)
    is_on = (wdf["pump_status"] == "ON").to_numpy()
    curr = wdf["pump_current_a"].to_numpy(dtype=float)
    status_arr = wdf["sensor_status"].to_numpy()
    is_ok = (status_arr == "OK") & (~np.isnan(wl))
    scn_arr = wdf["scenario_id"].to_numpy()

    # Interval widths (minutes) for accurate ON duration across variable 1/5/15-min cadences
    dt_next = np.empty(len(t_min), dtype=float)
    if len(t_min) > 1:
        dt_next[:-1] = np.clip(np.diff(t_min), 1.0, 15.0)
        dt_next[-1] = dt_next[-2]
    else:
        dt_next[0] = 15.0

    # Mark settled pump-OFF readings (>= 60 min after last ON reading)
    settled_off = np.zeros(len(t_min), dtype=bool)
    last_on_time = -1e9
    for idx in range(len(t_min)):
        if is_on[idx]:
            last_on_time = t_min[idx]
        elif (t_min[idx] - last_on_time) >= 60.0:
            settled_off[idx] = True

    # Detect distinct OFF -> ON pumping sessions
    prev_on = np.concatenate([[False], is_on[:-1]])
    next_off = np.concatenate([is_on[1:], [False]])
    start_indices = np.where((~prev_on) & is_on)[0]
    end_indices = np.where(is_on & (~next_off))[0]

    session_metrics_by_date: Dict[str, List[Dict[str, float]]] = {}
    for k in range(len(start_indices)):
        s_idx = int(start_indices[k])
        e_idx = int(end_indices[k])  # last ON sample
        s_time = t_min[s_idx]
        # Effective pump stop time: one sample step after last ON reading (or next OFF sample)
        e_time = t_min[e_idx + 1] if (e_idx + 1 < len(t_min)) else (t_min[e_idx] + dt_next[e_idx])
        dur_min = max(1.0, e_time - s_time)
        s_date = str(dates[s_idx])

        # Pre-pumping resting water level: valid OFF readings in [s_time - 60, s_time)
        pre_mask = (t_min >= s_time - 60.0) & (t_min < s_time) & is_ok & (~is_on)
        if pre_mask.sum() < 2:
            pre_mask = (t_min >= s_time - 180.0) & (t_min < s_time) & is_ok & (~is_on)
        if pre_mask.sum() < 1:
            continue
        pre_rest = float(np.median(wl[pre_mask]))

        # Maximum drawdown during pumping window
        pump_ok = is_ok[s_idx : e_idx + 1]
        if pump_ok.sum() < 2:
            continue
        pump_wl = wl[s_idx : e_idx + 1][pump_ok]
        max_pump_wl = float(np.max(pump_wl))
        dd_m = max(0.0, max_pump_wl - pre_rest)
        dd_rate = dd_m / (dur_min / 60.0) if dur_min >= 5.0 else np.nan

        # Recovery window: from e_time up to next session start or +360 min
        next_s_time = t_min[start_indices[k + 1]] if (k + 1 < len(start_indices)) else (e_time + 360.0)
        rec_limit = min(next_s_time, e_time + 360.0)
        rec_mask = (t_min >= e_time) & (t_min < rec_limit) & is_ok & (~is_on)

        rec_time_min = np.nan
        rec_rate = np.nan
        if rec_mask.sum() >= 2 and dd_m >= 0.30:
            rec_t = t_min[rec_mask]
            rec_wl = wl[rec_mask]
            depth_at_stop = max_pump_wl if (rec_t[0] - e_time > 10.0) else float(rec_wl[0])
            # 90% recovery threshold
            target_wl = pre_rest + (1.0 - RECOVERY_THRESHOLD_FRACTION) * dd_m
            hit_idx = np.where(rec_wl <= target_wl)[0]
            if len(hit_idx) > 0:
                h = int(hit_idx[0])
                dt_rec = max(1.0, float(rec_t[h] - e_time))
                rec_time_min = dt_rec
                rec_rate = max(0.0, (depth_at_stop - float(rec_wl[h])) / (dt_rec / 60.0))
            elif (rec_t[-1] - e_time) >= 45.0:
                dt_obs = max(1.0, float(rec_t[-1] - e_time))
                drop = max(0.0, depth_at_stop - float(rec_wl[-1]))
                if drop > 0.2:
                    rec_rate = drop / (dt_obs / 60.0)

        session_metrics_by_date.setdefault(s_date, []).append(
            {
                "drawdown_m": dd_m,
                "drawdown_rate_m_per_hour": dd_rate,
                "recovery_rate_m_per_hour": rec_rate,
                "recovery_time_min": rec_time_min,
            }
        )

    # Aggregate daily features
    daily_rows = []
    # Precompute day index slices via searchsorted / boundary scan
    day_change = np.where(dates[1:] != dates[:-1])[0] + 1
    bounds = np.concatenate([[0], day_change, [len(dates)]])

    for b_idx in range(len(unique_dates)):
        i0, i1 = int(bounds[b_idx]), int(bounds[b_idx + 1])
        d_str = str(dates[i0])

        d_wl = wl[i0:i1]
        d_ok = is_ok[i0:i1]
        d_on = is_on[i0:i1]
        d_settled = settled_off[i0:i1] & d_ok
        d_curr = curr[i0:i1]
        d_dt = dt_next[i0:i1]
        d_scn = scn_arr[i0:i1]

        # Resting water level: settled valid pump-OFF readings; fallback to valid pump-OFF readings
        if d_settled.sum() >= 3:
            rest_vals = d_wl[d_settled]
        else:
            off_ok = (~d_on) & d_ok
            rest_vals = d_wl[off_ok]

        resting_wl = round(float(np.median(rest_vals)), 3) if len(rest_vals) >= 2 else np.nan
        resting_var = round(float(np.std(rest_vals, ddof=1)), 3) if len(rest_vals) >= 3 else np.nan

        valid_wl = d_wl[d_ok]
        wl_var = round(float(np.std(valid_wl, ddof=1)), 3) if len(valid_wl) >= 3 else np.nan

        # Sessions starting on this day
        starts_today = int(np.sum((start_indices >= i0) & (start_indices < i1)))
        pump_dur = float(np.sum(d_dt[d_on]))
        avg_curr = round(float(np.mean(d_curr[d_on])), 2) if d_on.sum() > 0 else np.nan

        sess_list = session_metrics_by_date.get(d_str, [])
        if sess_list:
            dd_vals = [s["drawdown_m"] for s in sess_list if not np.isnan(s["drawdown_m"])]
            ddr_vals = [s["drawdown_rate_m_per_hour"] for s in sess_list if not np.isnan(s["drawdown_rate_m_per_hour"])]
            rr_vals = [s["recovery_rate_m_per_hour"] for s in sess_list if not np.isnan(s["recovery_rate_m_per_hour"])]
            rt_vals = [s["recovery_time_min"] for s in sess_list if not np.isnan(s["recovery_time_min"])]

            dd_mean = round(float(np.mean(dd_vals)), 3) if dd_vals else np.nan
            dd_max = round(float(np.max(dd_vals)), 3) if dd_vals else np.nan
            ddr_mean = round(float(np.mean(ddr_vals)), 3) if ddr_vals else np.nan
            rr_mean = round(float(np.mean(rr_vals)), 3) if rr_vals else np.nan
            rt_mean = round(float(np.mean(rt_vals)), 2) if rt_vals else np.nan
        else:
            dd_mean = dd_max = ddr_mean = rr_mean = rt_mean = np.nan

        non_base = [str(s) for s in d_scn if s != "BASELINE_NORMAL"]
        day_scn = non_base[0] if non_base else "BASELINE_NORMAL"

        bad_frac = 1.0 - (float(d_ok.sum()) / max(1, i1 - i0))
        if bad_frac > 0.20:
            q_flag = "SENSOR_DEGRADED"
        elif starts_today == 0 and pump_dur == 0.0:
            q_flag = "NO_PUMPING_REST_DAY"
        elif starts_today > 0 and np.isnan(rt_mean):
            q_flag = "PARTIAL_RECOVERY"
        else:
            q_flag = "VALID"

        daily_rows.append(
            {
                "well_id": wid,
                "observation_date": d_str,
                "resting_water_level_m": resting_wl,
                "resting_level_variability_m": resting_var,
                "drawdown_m": dd_mean,
                "maximum_drawdown_m": dd_max,
                "drawdown_rate_m_per_hour": ddr_mean,
                "recovery_rate_m_per_hour": rr_mean,
                "recovery_time_min": rt_mean,
                "pump_duration_min": round(pump_dur, 1),
                "pumping_sessions_per_day": starts_today,
                "average_pump_current_a": avg_curr,
                "water_level_variability_m": wl_var,
                "fingerprint_deviation_score": np.nan,  # filled per-well below
                "scenario_id": day_scn,
                "feature_quality_flag": q_flag,
                "data_source": DATA_SOURCE,
            }
        )

    out_df = pd.DataFrame(daily_rows)

    # Per-well baseline deviation score (fit strictly on each well's training-period BASELINE_NORMAL days)
    feat_cols = [
        "resting_water_level_m",
        "drawdown_m",
        "drawdown_rate_m_per_hour",
        "recovery_rate_m_per_hour",
        "pump_duration_min",
        "pumping_sessions_per_day",
    ]
    base_mask = (
        (out_df["observation_date"] <= TRAIN_END_DATE)
        & (out_df["scenario_id"] == "BASELINE_NORMAL")
        & (out_df["feature_quality_flag"] == "VALID")
    )
    if base_mask.sum() < 15:
        base_mask = out_df["observation_date"] <= TRAIN_END_DATE

    base_df = out_df.loc[base_mask, feat_cols]
    medians = base_df.median(skipna=True)
    mads = (base_df - medians).abs().median(skipna=True) * 1.4826
    stds = base_df.std(skipna=True)
    scales = mads.fillna(stds).combine(stds, lambda m, s: max(float(m or 0.0), float(s or 0.0) * 0.5, 0.15))

    z_sq_sum = np.zeros(len(out_df), dtype=float)
    z_cnt = np.zeros(len(out_df), dtype=float)
    for col in feat_cols:
        med = float(medians[col]) if pd.notna(medians[col]) else np.nan
        sc = float(scales[col]) if pd.notna(scales[col]) else 1.0
        if np.isnan(med) or sc <= 0:
            continue
        vals = out_df[col].to_numpy(dtype=float)
        valid = ~np.isnan(vals)
        z = np.zeros_like(vals)
        z[valid] = np.clip((vals[valid] - med) / sc, -10.0, 10.0)
        z_sq_sum[valid] += z[valid] ** 2
        z_cnt[valid] += 1.0

    dev_score = np.where(z_cnt > 0, np.sqrt(z_sq_sum / np.maximum(1.0, z_cnt)), np.nan)
    out_df["fingerprint_deviation_score"] = np.round(dev_score, 3)
    return out_df


def build_well_fingerprint_dataset(monitoring_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Dataset 2 (`well_fingerprint.csv`) from Dataset 1 (`well_monitoring.csv`)."""
    parts = []
    for _, wdf in monitoring_df.groupby("well_id", sort=True):
        parts.append(_compute_well_daily_fingerprints(wdf))
    fp_df = pd.concat(parts, ignore_index=True)
    fp_df = fp_df.sort_values(["well_id", "observation_date"]).reset_index(drop=True)
    return fp_df
