"""Automated data validation and quality reporting for AQUATRACE.

Verifies primary-key uniqueness, referential integrity, chronological order,
physical bounds, pump-current consistency, time-series agreement of drawdown and
recovery metrics, flow-meter volume rules, missingness handling, regional
consistency, and ML leakage invariants.
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import (
    DATA_SOURCE,
    EVENTS_DIR,
    METADATA_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    RECOVERY_THRESHOLD_FRACTION,
    REPORTS_DIR,
)
from src.evaluation.leakage_checks import run_all_leakage_checks
from src.training.train_anomaly import ANOMALY_FEATURES
from src.training.train_event_classifier import EVENT_ALL_FEATURES
from src.training.train_recovery import RECOVERY_ALL_FEATURES
from src.training.train_seasonal import GB_COMPARE_CAT_FEATURES, GB_COMPARE_NUM_FEATURES


def _missing_summary(df: pd.DataFrame, name: str) -> List[Dict[str, object]]:
    rows = []
    n = len(df)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "dataset": name,
                "column": col,
                "missing_count": miss,
                "missing_pct": round(100.0 * miss / max(1, n), 3),
            }
        )
    return rows


def run_validation(write_reports: bool = True) -> Dict[str, object]:
    """Run all automated data validation and leakage checks across AQUATRACE datasets."""
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")
    mon_df = pd.read_csv(RAW_DIR / "well_monitoring.csv")
    fp_df = pd.read_csv(PROCESSED_DIR / "well_fingerprint.csv")
    seas_df = pd.read_csv(PROCESSED_DIR / "seasonal_groundwater.csv")
    events_df = pd.read_csv(EVENTS_DIR / "extraction_recovery_events.csv")

    checks: List[Dict[str, object]] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Primary key uniqueness
    _record("pk_wells", wells_df["well_id"].is_unique, f"{len(wells_df)} unique well_ids")
    _record(
        "pk_well_monitoring",
        not mon_df.duplicated(subset=["well_id", "timestamp"]).any(),
        f"{len(mon_df):,} rows checked",
    )
    _record(
        "pk_well_fingerprint",
        not fp_df.duplicated(subset=["well_id", "observation_date"]).any(),
        f"{len(fp_df):,} rows checked",
    )
    _record(
        "pk_seasonal_groundwater",
        not seas_df.duplicated(subset=["well_id", "date"]).any(),
        f"{len(seas_df):,} rows checked",
    )
    _record(
        "pk_events",
        events_df["event_id"].is_unique and events_df["scenario_id"].is_unique,
        f"{len(events_df)} unique event_id and scenario_id",
    )

    # 2. Referential integrity (well_id & region_id)
    valid_wells = set(wells_df["well_id"])
    well_to_reg = dict(zip(wells_df["well_id"], wells_df["region_id"]))
    fk_ok = (
        set(mon_df["well_id"]).issubset(valid_wells)
        and set(fp_df["well_id"]).issubset(valid_wells)
        and set(seas_df["well_id"]).issubset(valid_wells)
        and set(events_df["well_id"]).issubset(valid_wells)
    )
    reg_ok = (
        (mon_df["region_id"] == mon_df["well_id"].map(well_to_reg)).all()
        and (seas_df["region_id"] == seas_df["well_id"].map(well_to_reg)).all()
        and (events_df["region_id"] == events_df["well_id"].map(well_to_reg)).all()
    )
    _record("referential_integrity_wells_regions", fk_ok and reg_ok, "All well_id and region_id foreign keys match wells.csv")

    # 3. Valid ISO 8601 timestamps & chronological order per well
    ts_parsed = pd.to_datetime(mon_df["timestamp"], format="ISO8601", errors="coerce")
    ts_valid = ts_parsed.notna().all()
    # Verify monotonic order within each well
    mon_ts_check = mon_df.assign(_ts=ts_parsed).groupby("well_id")["_ts"].is_monotonic_increasing.all()
    _record(
        "timestamps_iso_chronological",
        bool(ts_valid and mon_ts_check),
        f"Span: {ts_parsed.min().isoformat()} to {ts_parsed.max().isoformat()}",
    )

    # 4. Data source always SYNTHETIC & physical water-level bounds
    ds_ok = (
        (wells_df["data_source"] == DATA_SOURCE).all()
        and (mon_df["data_source"] == DATA_SOURCE).all()
        and (fp_df["data_source"] == DATA_SOURCE).all()
        and (seas_df["data_source"] == DATA_SOURCE).all()
        and (events_df["data_source"] == DATA_SOURCE).all()
    )
    _record("data_source_synthetic", bool(ds_ok), "All 5 datasets tagged SYNTHETIC")

    well_bottom = mon_df["well_id"].map(dict(zip(wells_df["well_id"], wells_df["well_depth_m"])))
    valid_wl = mon_df["water_level_depth_m"].dropna()
    valid_bottom = well_bottom.loc[valid_wl.index]
    bounds_ok = bool((valid_wl >= 0.5).all() and (valid_wl <= valid_bottom - 0.5 + 1e-6).all())
    rain_ok = bool((mon_df["rainfall_mm"] >= 0.0).all() and (mon_df["pump_current_a"] >= 0.0).all())
    _record(
        "physical_bounds_water_level_and_rain",
        bounds_ok and rain_ok,
        f"Valid water_level_depth_m in [{valid_wl.min():.2f}, {valid_wl.max():.2f}] m, strictly above well bottom",
    )

    # 5. Pump current vs pump_status consistency (allowing documented SENSOR_FAULT / PUMP_STATUS_MISMATCH)
    exempt_scn = set(
        events_df.loc[events_df["event_label"].isin(["PUMP_STATUS_MISMATCH", "SENSOR_FAULT"]), "scenario_id"]
    )
    non_exempt = mon_df[~mon_df["scenario_id"].isin(exempt_scn)]
    off_bad = int(((non_exempt["pump_status"] == "OFF") & (non_exempt["pump_current_a"] >= 0.6)).sum())
    on_bad = int(((non_exempt["pump_status"] == "ON") & (non_exempt["pump_current_a"] <= 2.5)).sum())
    _record(
        "pump_current_status_consistency",
        off_bad == 0 and on_bad == 0,
        f"Violations outside documented faults/mismatches: OFF_high_curr={off_bad}, ON_low_curr={on_bad}",
    )

    # 6. Missingness consistency: null water_level_depth_m agrees with MISSING_READING
    miss_wl = mon_df["water_level_depth_m"].isna()
    miss_status = mon_df["sensor_status"] == "MISSING_READING"
    _record(
        "explicit_missing_reading_alignment",
        bool((miss_wl == miss_status).all()),
        f"Missing readings count: {int(miss_wl.sum()):,} ({100.0 * miss_wl.mean():.2f}%)",
    )

    # 7. Actual volume only populated when simulated flow meter exists & distinct from authorized
    well_meter_map = dict(zip(wells_df["well_id"], wells_df["has_flow_meter"]))
    has_actual = events_df["actual_volume_litres"].notna()
    meter_wells_ok = bool(events_df.loc[has_actual, "well_id"].map(well_meter_map).all())
    distinct_vol = bool(
        (events_df.loc[has_actual, "actual_volume_litres"] != events_df.loc[has_actual, "authorized_volume_litres"]).all()
    )
    _record(
        "flow_meter_actual_volume_rules",
        meter_wells_ok and distinct_vol,
        f"Populated actual_volume_litres={int(has_actual.sum())}/{len(events_df)} events; 100% on flow-meter wells and distinct from authorized",
    )

    # 8. Recovery threshold and time-series agreement on COMPLETE events
    rec_thresh_ok = bool((events_df["recovery_threshold_fraction"] == RECOVERY_THRESHOLD_FRACTION).all())
    complete_ev = events_df[events_df["event_quality"] == "COMPLETE"].copy()
    # Cross-check a deterministic sample of 120 complete events directly against Dataset 1
    sample_ev = complete_ev.iloc[:: max(1, len(complete_ev) // 120)].copy()
    origin_ts = pd.Timestamp("2025-01-01T00:00:00+05:30")
    mon_grouped = {wid: g.sort_values("timestamp") for wid, g in mon_df.groupby("well_id", sort=False)}
    max_dd_diff = 0.0
    rec_agree = True
    for _, ev in sample_ev.iterrows():
        wdf = mon_grouped[ev["well_id"]]
        t_min = ((pd.to_datetime(wdf["timestamp"]) - origin_ts).dt.total_seconds() / 60.0).to_numpy(dtype=float)
        s_m = (pd.to_datetime(ev["event_start_time"]) - origin_ts).total_seconds() / 60.0
        e_m = (pd.to_datetime(ev["event_end_time"]) - origin_ts).total_seconds() / 60.0
        ok = (wdf["sensor_status"] == "OK").to_numpy() & wdf["water_level_depth_m"].notna().to_numpy()
        wl = wdf["water_level_depth_m"].to_numpy(dtype=float)
        pmask = (t_min >= s_m) & (t_min <= e_m) & ok
        recomputed_dd = float(np.max(wl[pmask]) - ev["pre_pumping_resting_level_m"])
        max_dd_diff = max(max_dd_diff, abs(recomputed_dd - float(ev["maximum_drawdown_m"])))
        # Verify recovery depth at event_end + recovery_time_min meets 90% threshold
        rec_t_abs = e_m + float(ev["recovery_time_min"])
        idx_rec = np.where((np.abs(t_min - rec_t_abs) < 0.6) & ok)[0]
        if len(idx_rec) > 0:
            target_wl = float(ev["pre_pumping_resting_level_m"]) + (1.0 - RECOVERY_THRESHOLD_FRACTION) * float(
                ev["maximum_drawdown_m"]
            )
            if wl[idx_rec[0]] > target_wl + 0.05:
                rec_agree = False

    _record(
        "timeseries_drawdown_recovery_agreement",
        rec_thresh_ok and max_dd_diff < 0.02 and rec_agree,
        f"Checked {len(sample_ev)} COMPLETE events: max drawdown discrepancy={max_dd_diff:.4f} m, 90% recovery threshold verified",
    )

    # 9. Scenario label alignment with underlying physics/telemetry
    mismatch_ev = events_df[events_df["event_label"] == "PUMP_STATUS_MISMATCH"]["scenario_id"]
    mm_rows = mon_df[mon_df["scenario_id"].isin(mismatch_ev)]
    mm_discrepancy = int(
        (
            ((mm_rows["pump_status"] == "OFF") & (mm_rows["pump_current_a"] > 2.0))
            | ((mm_rows["pump_status"] == "ON") & (mm_rows["pump_current_a"] < 0.5))
        ).sum()
    )
    reg_ev = events_df[events_df["event_label"] == "REGIONAL_SEASONAL_DECLINE"].copy()
    reg_ev["date"] = reg_ev["event_start_time"].str.slice(0, 10)
    reg_join = reg_ev.merge(seas_df[["well_id", "date", "regional_groundwater_trend_m"]], on=["well_id", "date"], how="left")
    reg_elevated_frac = float((reg_join["regional_groundwater_trend_m"] > 0.4).mean())
    _record(
        "scenario_label_ground_truth_alignment",
        mm_discrepancy > 100 and reg_elevated_frac > 0.70,
        f"Mismatch telemetry rows={mm_discrepancy}; regional decline events in elevated regional trend={reg_elevated_frac:.1%}",
    )

    # 10. Seasonal & regional consistency across peers
    seas_valid_peers = bool((seas_df["nearby_well_count"] >= 5).mean() > 0.90)
    _record(
        "seasonal_peer_consistency",
        seas_valid_peers,
        f"Mean peer wells per observation={seas_df['nearby_well_count'].mean():.2f}; regional_decline_indicator counts={seas_df['regional_decline_indicator'].value_counts().to_dict()}",
    )

    # 11. Leakage checks
    leak_res = run_all_leakage_checks(
        events_df=events_df,
        fingerprint_df=fp_df,
        wells_df=wells_df,
        model_feature_registry={
            "anomaly_model": ANOMALY_FEATURES,
            "seasonal_model": GB_COMPARE_NUM_FEATURES + GB_COMPARE_CAT_FEATURES,
            "recovery_model": RECOVERY_ALL_FEATURES,
            "event_classifier": EVENT_ALL_FEATURES,
        },
    )
    _record(
        "ml_leakage_guards",
        bool(leak_res["all_passed"]),
        f"Passed {len(leak_res['checks'])} anti-leakage checks across splits & features",
    )

    all_passed = all(c["passed"] for c in checks)

    # Summary statistics for reports
    miss_tables = (
        _missing_summary(wells_df, "wells.csv")
        + _missing_summary(mon_df, "well_monitoring.csv")
        + _missing_summary(fp_df, "well_fingerprint.csv")
        + _missing_summary(seas_df, "seasonal_groundwater.csv")
        + _missing_summary(events_df, "extraction_recovery_events.csv")
    )
    class_dist = events_df["event_label"].value_counts().to_dict()
    class_pct = {k: round(100.0 * v / len(events_df), 2) for k, v in class_dist.items()}

    summary = {
        "all_checks_passed": all_passed,
        "checks": checks,
        "row_counts": {
            "wells.csv": int(len(wells_df)),
            "well_monitoring.csv": int(len(mon_df)),
            "well_fingerprint.csv": int(len(fp_df)),
            "seasonal_groundwater.csv": int(len(seas_df)),
            "extraction_recovery_events.csv": int(len(events_df)),
        },
        "well_coverage": {
            "total_wells": int(wells_df["well_id"].nunique()),
            "regions": wells_df["region_id"].value_counts().to_dict(),
            "aquifer_types": wells_df["aquifer_type"].value_counts().to_dict(),
        },
        "time_coverage": {
            "monitoring_start": str(mon_df["timestamp"].min()),
            "monitoring_end": str(mon_df["timestamp"].max()),
            "days_per_well": int(fp_df.groupby("well_id")["observation_date"].nunique().min()),
        },
        "event_class_distribution": class_dist,
        "event_class_pct": class_pct,
        "event_quality_distribution": events_df["event_quality"].value_counts().to_dict(),
        "missing_summary": miss_tables,
    }

    if write_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        _write_data_quality_report(summary)
        _write_dataset_summary_report(summary, wells_df, events_df)

    return summary


def _write_data_quality_report(summary: Dict[str, object]) -> None:
    lines = [
        "# AQUATRACE Synthetic Data Quality & Validation Report",
        "",
        "> **Provenance Notice:** All datasets audited in this report are 100% **SYNTHETIC**.",
        "",
        f"**Overall Validation Status:** {'ALL CHECKS PASSED' if summary['all_checks_passed'] else 'FAILURES DETECTED'}",
        "",
        "## 1. Automated Validation Checks",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    for c in summary["checks"]:
        status = "PASS" if c["passed"] else "FAIL"
        lines.append(f"| `{c['check']}` | {status} | {c['detail']} |")

    lines.extend(
        [
            "",
            "## 2. Dataset Row Counts & Coverage",
            "",
            "| Dataset | Row Count |",
            "|---|---:|",
        ]
    )
    for k, v in summary["row_counts"].items():
        lines.append(f"| `{k}` | {v:,} |")

    lines.extend(
        [
            "",
            f"- **Well coverage:** {summary['well_coverage']['total_wells']} independent synthetic borewells across 5 Telangana regions.",
            f"- **Time coverage:** `{summary['time_coverage']['monitoring_start']}` to `{summary['time_coverage']['monitoring_end']}` ({summary['time_coverage']['days_per_well']} days/well).",
            "",
            "## 3. Missing-Value Audit (Non-Zero Missingness & Key Columns)",
            "",
            "| Dataset | Column | Missing Count | Missing % |",
            "|---|---|---:|---:|",
        ]
    )
    for row in summary["missing_summary"]:
        if row["missing_count"] > 0:
            lines.append(
                f"| `{row['dataset']}` | `{row['column']}` | {row['missing_count']:,} | {row['missing_pct']:.3f}% |"
            )

    (REPORTS_DIR / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_dataset_summary_report(
    summary: Dict[str, object],
    wells_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> None:
    lines = [
        "# AQUATRACE Synthetic Dataset Summary",
        "",
        "> **Disclaimer:** All records are fully **SYNTHETIC** (`data_source = SYNTHETIC`) and generated from an independent-borewell hydrogeological simulation (seed=42). They do not represent real-world measured groundwater data.",
        "",
        "## 1. Borewell Population Overview",
        "",
        f"- **Total Synthetic Borewells:** {len(wells_df)}",
        f"- **Regions (10 wells each):** {', '.join(sorted(wells_df['region_id'].unique()))}",
        f"- **Well Depth Range:** {wells_df['well_depth_m'].min():.1f} m to {wells_df['well_depth_m'].max():.1f} m",
        f"- **Baseline Resting Depth Range:** {wells_df['baseline_resting_water_depth_m'].min():.2f} m to {wells_df['baseline_resting_water_depth_m'].max():.2f} m",
        f"- **Flow Meter Availability:** {int(wells_df['has_flow_meter'].sum())}/{len(wells_df)} wells simulated with inline flow meters",
        "",
        "### Aquifer Distribution",
        "",
        "| Aquifer Type (Synthetic) | Count |",
        "|---|---:|",
    ]
    for aq, cnt in summary["well_coverage"]["aquifer_types"].items():
        lines.append(f"| `{aq}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 2. Event Scenario Distribution (Illustrative Synthetic Prevalence)",
            "",
            "| Event Label | Count | Share (%) |",
            "|---|---:|---:|",
        ]
    )
    for lbl, cnt in summary["event_class_distribution"].items():
        lines.append(f"| `{lbl}` | {cnt} | {summary['event_class_pct'][lbl]:.2f}% |")

    lines.extend(
        [
            "",
            "## 3. Event Quality Distribution",
            "",
            "| Event Quality | Count |",
            "|---|---:|",
        ]
    )
    for q, cnt in summary["event_quality_distribution"].items():
        lines.append(f"| `{q}` | {cnt} |")

    (REPORTS_DIR / "dataset_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = run_validation(write_reports=True)
    print(json.dumps({k: v for k, v in res.items() if k != "missing_summary"}, indent=2))
