"""Generate Telangana Data Quality Report and Model Integration Assessment from verified profiling/cleaning outputs.

Usage:
    python -m src.real_telangana.generate_reports
"""

from __future__ import annotations

import json
from typing import Dict

from src.config import DATA_DIR, REPORTS_DIR
from src.real_telangana.clean_datasets import STANDARD_COLUMNS

TELANGANA_PROCESSED_DIR = DATA_DIR / "real_telangana" / "processed"
TELANGANA_REPORTS_DIR = REPORTS_DIR / "telangana"


def generate_telangana_reports() -> None:
    """Write Markdown data quality, feature-prep, and model-integration reports."""
    prof = json.loads((TELANGANA_REPORTS_DIR / "profiling_summary.json").read_text(encoding="utf-8"))
    clean = json.loads((TELANGANA_PROCESSED_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))

    m = prof["manual"]
    t = prof["telemetry"]
    mc = clean["manual"]
    tc = clean["telemetry"]
    cross = prof["cross_dataset_comparison"]

    # 1. Data Quality Report (Task 5)
    dq_lines = [
        "# AQUATRACE — Real Telangana Groundwater Data Quality Report",
        "",
        "> **Provenance Notice:** The datasets audited here are **REAL** Telangana Ground Water Department (`Telangana GW`) observations (`data_source = REAL_TELANGANA_GWD`). They are stored completely separately from AQUATRACE's `SYNTHETIC` datasets and contain **no** pump current, voltage, runtime, extraction volume, or illegal-extraction labels.",
        "",
        "## 1. Dataset Descriptions & Standardized Schema",
        "",
        f"- **Manual Dataset (`{m['file']}`):** Historical manual piezometer/well readings across `{m['unique_stations']:,}` stations in `{m['unique_districts']}` districts (`2007–2020`), stored in column `{m['groundwater_column']}`. Cleaned output: `data/real_telangana/processed/telangana_manual_clean.csv`.",
        f"- **Telemetry Dataset (`{t['file']}`):** Automated digital water-level recorder (DWLR) telemetry across `{t['unique_stations']}` stations in `{t['unique_districts']}` districts, stored in column `{t['groundwater_column']}`. Cleaned output: `data/real_telangana/processed/telangana_telemetry_clean.csv`.",
        f"- **Standardized Schema (14 columns, kept separate per dataset):** `{', '.join(STANDARD_COLUMNS)}`.",
        "",
        "## 2. Coverage & Summary Statistics",
        "",
        "| Metric | Manual Dataset | Telemetry Dataset |",
        "|---|---:|---:|",
        f"| Raw / Cleaned Row Count | {m['rows']:,} / {mc['output_rows']:,} | {t['rows']:,} / {tc['output_rows']:,} |",
        f"| Unique Stations | {m['unique_stations']:,} | {t['unique_stations']} |",
        f"| Unique Districts | {m['unique_districts']} | {t['unique_districts']} |",
        f"| Earliest Timestamp | `{m['timestamps']['min_timestamp']}` | `{t['timestamps']['min_timestamp']}` |",
        f"| Latest Timestamp | `{m['timestamps']['max_timestamp']}` | `{t['timestamps']['max_timestamp']}` |",
        f"| Invalid / Unparsed Timestamps | {m['timestamps']['invalid_or_missing_timestamps']} | {t['timestamps']['invalid_or_missing_timestamps']} |",
        f"| Valid Lat/Lon Rows | {m['coordinates']['rows_with_valid_lat_lon']:,} / {m['rows']:,} | {t['coordinates']['rows_with_valid_lat_lon']:,} / {t['rows']:,} |",
        f"| Lat Range | {m['coordinates']['lat_min']} to {m['coordinates']['lat_max']} | {t['coordinates']['lat_min']} to {t['coordinates']['lat_max']} |",
        f"| Lon Range | {m['coordinates']['lon_min']} to {m['coordinates']['lon_max']} | {t['coordinates']['lon_min']} to {t['coordinates']['lon_max']} |",
        "",
        "## 3. Actual Sampling Frequencies (Verified vs. Labelled)",
        "",
        "### Manual Dataset (Labelled *Quarterly*, Actually Predominantly *Monthly*)",
        f"- **Median interval across all {m['unique_stations']:,} stations:** `{m['sampling_intervals']['median_days_across_stations']['median']} days` (`744.0 hours`; p25 = `720.0h`, p75 = `744.0h`, min = `{m['sampling_intervals']['min_hours']}h`, max = `{m['sampling_intervals']['max_hours']}h`).",
        "- **Observed interval breakdown (`152,597` intervals):**",
    ]
    for b_k, b_v in m["sampling_intervals"]["interval_bucket_counts"].items():
        dq_lines.append(f"  - `{b_k}`: `{b_v:,}` ({100.0 * b_v / m['sampling_intervals']['total_intervals']:.2f}%)")

    dq_lines.extend(
        [
            f"- **Stations with < {m['station_sufficiency']['min_obs_threshold']} observations:** `{m['station_sufficiency']['insufficient_station_count']}` (min = `{m['station_sufficiency']['obs_per_station_min']}`, median = `{m['station_sufficiency']['obs_per_station_median']}`, max = `{m['station_sufficiency']['obs_per_station_max']}`).",
            "",
            "### Telemetry Dataset (Labelled *6-Hourly*)",
            f"- **Median interval:** `{t['sampling_intervals']['median_hours']} hours` (`0.25 days`; min = `{t['sampling_intervals']['min_hours']}h` [1 min], max = `{t['sampling_intervals']['max_hours']}h` [~6.25-year gap from a single `1999-11-30` timestamp]).",
            "- **Observed interval breakdown (`3,849` intervals):**",
        ]
    )
    for b_k, b_v in t["sampling_intervals"]["interval_bucket_counts"].items():
        dq_lines.append(f"  - `{b_k}`: `{b_v:,}` ({100.0 * b_v / t['sampling_intervals']['total_intervals']:.2f}%)")

    dq_lines.extend(
        [
            f"- **Stations with < {t['station_sufficiency']['min_obs_threshold']} observations:** `{t['station_sufficiency']['insufficient_station_count']} / {t['unique_stations']}` (`{', '.join(t['station_sufficiency']['insufficient_stations_sample'])}`; min = `{t['station_sufficiency']['obs_per_station_min']}` obs, median = `{t['station_sufficiency']['obs_per_station_median']}`, max = `{t['station_sufficiency']['obs_per_station_max']}`).",
            "",
            "## 4. Missing-Value, Duplicate & Outlier Audit",
            "",
            "### Missing Values & Placeholders",
            f"- **Manual Raw -> Cleaned:** `RL_MSL` is 100% null (`153,621` rows; dropped in standardized schema). `Latitude`/`Longitude` are missing in `{m['coordinates']['rows_missing_lat_lon']}` rows (`6` stations; left null, never invented). Placeholder `'-'` occurred in `Block` and `Village` (`{m['dash_placeholders_per_column']['Block']:,}` rows) and in `River`/`Basin` hierarchy (`153,621` rows); converted transparently to `NaN` in `block` and `village`.",
            f"- **Telemetry Raw -> Cleaned:** `0` missing values in coordinates or groundwater readings; `RL_MSL` is 100% null; `River`/`Basin` hierarchy had `3,865` `'-'` placeholders.",
            "",
            "### Duplicates",
            f"- **Manual:** Exact full-row duplicates = `{mc['exact_row_duplicates_detected']}`, content duplicates (excl. `SlNo`) = `{m['duplicates']['content_duplicates_excluding_slno']}`, `(station_id, timestamp)` duplicates = `{mc['station_timestamp_duplicates_detected']}`.",
            f"- **Telemetry:** Exact full-row duplicates = `{tc['exact_row_duplicates_detected']}`, content duplicates (excl. `SlNo`) = `{t['duplicates']['content_duplicates_excluding_slno']}`, `(station_id, timestamp)` duplicates = `{tc['station_timestamp_duplicates_detected']}`.",
            "",
            "### Groundwater-Level Distributions, Outliers & Sign Conventions",
            f"- **Manual (`water_level_m`):** Min = `{m['water_level_stats']['min_m']} m`, Median = `{m['water_level_stats']['median_m']} m`, Mean = `{m['water_level_stats']['mean_m']} m`, Max = `{m['water_level_stats']['max_m']} m`, Std = `{m['water_level_stats']['std_m']} m`.",
            f"  - Exact `0.0 m` readings: **`{m['water_level_stats']['exact_zero_count']:,}` (`{100.0 * m['water_level_stats']['exact_zero_count'] / m['rows']:.2f}%`)**; `{m['water_level_stats']['station_sign_conventions']['all_zero_stations']}` stations are 100% zero. Likely reflects unrecorded/dry/zero-padded entries in source exports—preserved unmodified until field datum verification.",
            f"  - Negative values: `{m['water_level_stats']['negative_count']}` (`min = {m['water_level_stats']['min_m']} m`, `3` mixed-sign stations). IQR outliers (`[{m['water_level_stats']['iqr_outlier_fences_m'][0]}, {m['water_level_stats']['iqr_outlier_fences_m'][1]}] m`): `{m['water_level_stats']['iqr_outlier_count']:,}`; consecutive jumps `> 10 m`: `{m['water_level_stats']['large_consecutive_jumps_gt_10m']:,}` (retained & documented).",
            f"- **Telemetry (`water_level_m`):** Min = `{t['water_level_stats']['min_m']} m`, Median = `{t['water_level_stats']['median_m']} m`, Mean = `{t['water_level_stats']['mean_m']} m`, Max = `{t['water_level_stats']['max_m']} m`, Std = `{t['water_level_stats']['std_m']} m`.",
            f"  - **Mixed sign conventions across stations:** `{t['water_level_stats']['station_sign_conventions']['negative_only_stations']}` negative-only stations (`{t['water_level_stats']['negative_count']:,}` readings, e.g. `-21.812 m`), `{t['water_level_stats']['station_sign_conventions']['positive_only_or_zero_stations']}` positive-only stations (`{t['water_level_stats']['positive_count']:,}` readings, e.g. `+31.4 m`), `{t['water_level_stats']['station_sign_conventions']['mixed_sign_stations']}` mixed-sign station (`TSGWD_1155`: `+29.3 m` to `-13.312 m`), `{t['water_level_stats']['station_sign_conventions']['all_zero_stations']}` all-zero station (`TSGWD_1457`, 1 row). Preserved unmodified.",
            "",
            "## 5. Cross-Dataset Station Comparison & Limitations",
            f"- All `{cross['shared_station_id_count']}` telemetry `station_id` values also appear in the manual dataset with identical `(latitude, longitude)` (`distance_km = 0.0`), but exhibit **different sign conventions and baseline levels** (e.g., `TSGWD_1380` manual `[0.00, 25.15] m` vs. telemetry `[-21.812, -15.14] m`). Therefore, the two cleaned datasets are **strictly kept separate** and never merged into one series.",
            "- **Key Limitations:** No pump status/current/runtime/flow volume; no illegal-extraction labels; 47.05% exact-`0.0` entries in manual data; mixed sign conventions in telemetry; 5/16 telemetry stations have `< 24` readings; `RL_MSL` is absent throughout.",
            "",
            "## 6. Recommended Uses",
            "- **Manual Dataset (`telangana_manual_clean.csv`):** Multi-year (`2007–2020`) district-level seasonal groundwater cycles, Mann-Kendall/Theil-Sen long-term regional trends across 33 Telangana districts, and leave-one-out regional peer baselines (after filtering or flagging exact-`0.0` non-readings).",
            "- **Telemetry Dataset (`telangana_telemetry_clean.csv`):** Exploratory sub-daily water-level fluctuation checks and sensor-continuity/sign-convention validation on the 11 stations with `>= 24` readings (late 2020), never as labelled pumping-event ground truth.",
        ]
    )
    (TELANGANA_REPORTS_DIR / "telangana_data_quality_report.md").write_text("\n".join(dq_lines), encoding="utf-8")

    # 2. Feature Engineering & Model Integration Assessment (Tasks 6 & 7)
    mi_lines = [
        "# AQUATRACE — Real Telangana Feature Engineering & Model Integration Assessment",
        "",
        "## Part 1: Future Feature Engineering Readiness (`src/real_telangana/feature_prep.py`)",
        "",
        "### Reliably Derivable Features (Groundwater-Level Only)",
        "Implemented non-destructively in `prepare_telangana_groundwater_features()` reusing AQUATRACE's `get_seasonal_period()`, `safe_theil_sen_slope()`, and `mann_kendall_test()`:",
        "1. `level_change`: Per-station consecutive difference $h_t - h_{t-1}$ (preserving each station's sign convention).",
        "2. `level_change_rate`: `level_change` divided by actual elapsed days $\\Delta t_{\\text{days}}$ (critical because manual intervals vary around 28–31 days with gaps, and telemetry includes 1-min bursts and multi-hour gaps).",
        "3. `rolling_level_mean`: Causal per-station rolling mean over recent observations (no future lookahead).",
        "4. `rolling_level_std`: Causal per-station rolling standard deviation (captures short-term variability).",
        "5. `monthly_groundwater_mean`: Per-station, per-calendar-month mean groundwater level.",
        "6. `seasonal_groundwater_change`: Shift in station mean across consecutive Telangana IMD seasons (`WINTER`, `PRE_MONSOON`, `SOUTHWEST_MONSOON`, `POST_MONSOON`).",
        "7. `yearly_groundwater_trend`: Station-level Theil-Sen slope (`m/year`) and Mann-Kendall $Z$/$p$ statistics (only computed where valid observations `>= 12`).",
        "",
        "### Explicitly Prohibited Features (Must NOT Be Generated from Public GWD Data)",
        "- **Pumping Drawdown (`drawdown_m`, `maximum_drawdown_m`, `drawdown_rate_m_per_hour`):** Must NOT be computed as pumping-event features because pump ON/OFF timestamps are absent, measurement sign conventions differ across stations, and monthly/6-hourly piezometer levels conflate regional seasonal head shifts with local pumping.",
        "- **IoT Pump/Meter Fields:** `pump_current`, `pump_voltage`, `pump_runtime`, `registered_flow`, and `registered_volume` do not exist in public Telangana GWD datasets and must NEVER be fabricated or inferred from water levels.",
        "",
        "---",
        "",
        "## Part 2: Integration Assessment for Models A, B, C, and D (No Retraining Performed)",
        "",
        "| Model | Current Schema / Inputs | Compatibility with Real Telangana Data | Assessment & Recommended Path |",
        "|---|---|---|---|",
        "| **Model A** (`anomaly_model.pkl`, Isolation Forest + Median/MAD) | 10 daily pumping-fingerprint features (`drawdown_m`, `maximum_drawdown_m`, `drawdown_rate_m_per_hour`, `recovery_rate_m_per_hour`, `pump_duration_min`, `pumping_sessions_per_day`, `average_pump_current_a`, `resting_water_level_m`, variabilities). | **Incompatible as-is** (8 of 10 features require pump telemetry). | **Level-Only Validation Track:** On the 11 telemetry stations with `>= 24` readings (after resolving mixed sign conventions like `TSGWD_1155`), Median/MAD or Isolation Forest can be evaluated on *groundwater-level-only* features (`water_level_m`, `level_change_rate`, `rolling_level_std`) to detect statistical level excursions—never labelled as illegal extraction. |",
        "| **Model B** (`event_classifier.pkl`, HistGradientBoostingClassifier) | 23 event-level features + 8 synthetic extraction scenario classes (`NORMAL_AUTHORIZED`, `EXCESS_AUTHORIZED`, `SUSPICIOUS_UNVERIFIED`, etc.). | **Not Compatible / Do Not Train.** | **Do NOT train or evaluate Model B** on these datasets: they lack pump current, pump status, authorized quotas, flow-meter volumes, and verified pumping-event labels. |",
        "| **Model C** (`recovery_model.pkl`, Quantile GBR) | 17 shutdown-time features predicting 90% post-shutdown recovery (`recovery_time_min`). | **Not Compatible / Do Not Train.** | **Do NOT use** sparse monthly/manual observations or unlabelled 6-hourly piezometer data to train or validate short-term pump-off recovery; pump stop times and pre-pumping resting baselines are unknown. |",
        "| **Model D** (`seasonal_model.pkl`, Theil-Sen + Mann-Kendall + LOO Peers) | `SeasonalRegionalAnalyzer` using trailing well level, leave-one-out regional peers, and rolling rainfall (`>= 10` obs, `>= 4` peers). | **Highly Compatible (Primary Target).** | **Directly applicable to `telangana_manual_clean.csv`** (`1,024` stations across `33` districts, `136–153` monthly readings over `2007–2020`). District-level leave-one-out peer comparison, Theil-Sen slopes, and Mann-Kendall tests can validate regional seasonal decline vs. localized station shifts once exact-`0.0` manual entries are audited/flagged and district rainfall is linked. |",
    ]
    (TELANGANA_REPORTS_DIR / "telangana_model_integration_assessment.md").write_text(
        "\n".join(mi_lines), encoding="utf-8"
    )


if __name__ == "__main__":
    generate_telangana_reports()
    print("Generated Telangana reports in:", TELANGANA_REPORTS_DIR)
