"""Generate station_reliability_report.md (Task 5) and model_d_readiness_assessment.md (Task 6).

Usage:
    python -m src.real_telangana.generate_reliability_and_model_d_reports
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import REPORTS_DIR
from src.training.train_seasonal import (
    GB_COMPARE_CAT_FEATURES,
    GB_COMPARE_NUM_FEATURES,
    SEASONAL_OUTPUT_CLASSES,
)

TELANGANA_REPORTS_DIR = REPORTS_DIR / "telangana"


def generate_reports() -> None:
    """Create station_reliability_report.md and model_d_readiness_assessment.md from verified outputs."""
    inv = json.loads((TELANGANA_REPORTS_DIR / "investigation_summary.json").read_text(encoding="utf-8"))
    tel_rel = pd.read_csv(TELANGANA_REPORTS_DIR / "telemetry_station_reliability.csv")
    man_rel = pd.read_csv(TELANGANA_REPORTS_DIR / "manual_station_reliability.csv")
    match_df = pd.read_csv(TELANGANA_REPORTS_DIR / "matching_station_comparison.csv")
    man_zero_st = pd.read_csv(TELANGANA_REPORTS_DIR / "manual_zero_station_stats.csv")
    tel_sign_df = pd.read_csv(TELANGANA_REPORTS_DIR / "telemetry_sign_stats.csv")

    z = inv["zero_investigation"]
    ts_1155 = inv["tsgwd_1155_detail"]

    # 1. Station Reliability Report (Task 5)
    lines = [
        "# AQUATRACE — Telangana Station Reliability & Convention Report",
        "",
        "> **Provenance & Confirmation Notice:** Derived from real Telangana Ground Water Department datasets (`data_source = REAL_TELANGANA_GWD`). Neither raw file contains populated `RL_MSL` metadata or documented sign/datum specifications; therefore, zero-reading causes and negative-vs-positive conventions remain **unverified** and must be confirmed with the Telangana Ground Water Department.",
        "",
        "## 1. Classification Rules Used",
        "",
        "| Quality Category | Telemetry Station Rules (`tel_6_hourly`) | Manual Station Rules (`manual_quarterly`) |",
        "|---|---|---|",
        "| **Suitable for analysis** | `n_obs >= 24`, `span_days >= 30`, consistent positive depth convention, zero sign flips, and multi-season coverage (none of the 16 telemetry stations currently meet multi-season coverage). | `n_obs >= 12`, `0%` exact zeros, `0` negative readings, `0` zero/non-zero jumps `> 10 m`, and valid coordinates. |",
        "| **Suitable with caution** | `n_obs >= 24`, `span_days >= 30`, positive-only readings (`0` sign flips), but limited to ~3 months (late 2020) and unconfirmed sensor datum vs. manual depths (`30.3–31.4 m`). | `n_obs >= 12` with no negative readings and `< 100%` zeros, but contains partial exact-`0.0` readings, zero-to-nonzero jumps `> 10 m`, or missing coordinates. |",
        "| **Insufficient data** | `n_obs < 24` OR `span_days < 30 days`. | `n_obs < 12` (currently `0` manual stations fall below 12 observations; min = `136`). |",
        "| **Measurement convention unverified** | `n_obs >= 24` and `span_days >= 30`, but readings are `negative_only`, `mixed_sign`, or `all_zero` without official datum documentation. | `100%` zero readings (`6` stations) OR contains negative readings (`3` stations). |",
        "",
        "## 2. Overall Station Reliability Summary",
        "",
        f"- **Telemetry Dataset (`16` stations):** {inv['reliability_category_counts']['telemetry']}",
        f"- **Manual Dataset (`1,024` stations):** {inv['reliability_category_counts']['manual']}",
        "- Full station-by-station CSV tables are exported in `reports/telangana/telemetry_station_reliability.csv` and `reports/telangana/manual_station_reliability.csv`.",
        "",
        "## 3. All 16 Telemetry Stations — Individual Reliability Table",
        "",
        "| Station ID | District | Obs | Date Range | Sampling Frequency | Missing | Zero % | Neg % | Pos % | Sign Changes | Quality Category | Concerns | Seasonal Suitability | Anomaly Suitability |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for _, r in tel_rel.iterrows():
        lines.append(
            f"| `{r['station_id']}` | {r['district']} | {r['n_obs']} | {r['date_range']} | {r['sampling_frequency']} | {r['missing_values']} | {r['zero_pct']:.2f}% | {r['negative_pct']:.2f}% | {r['positive_pct']:.2f}% | {r['sign_changes']} | **{r['quality_category']}** | {r['data_quality_concerns']} | {r['seasonal_suitability']} | {r['anomaly_suitability']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Manual Dataset Summary & Notable Flagged Stations (`1,024` Stations)",
            "",
            f"- **Suitable for analysis:** `{int((man_rel['quality_category'] == 'Suitable for analysis').sum())}` stations (`0%` zeros, `0` negative values, `136–153` monthly observations across `2007–2020`).",
            f"- **Suitable with caution:** `{int((man_rel['quality_category'] == 'Suitable with caution').sum())}` stations (partial exact-`0.0` entries, `>10 m` zero/non-zero jumps, or missing coordinates on `6` stations).",
            f"- **Measurement convention unverified:** `{int((man_rel['quality_category'] == 'Measurement convention unverified').sum())}` stations (`6` all-zero stations + `3` stations with negative values).",
            "",
            "### Six All-Zero Manual Stations (`100%` Exact `0.0 m`)",
            "| Station ID | District | Obs | Date Range |",
            "|---|---|---:|---|",
        ]
    )
    for st in z["all_zero_stations"]:
        lines.append(f"| `{st['station_id']}` | {st['district']} | {st['n_obs']} | {st['date_min']} to {st['date_max']} |")

    neg_man = man_zero_st[man_zero_st["n_neg"] > 0]
    lines.extend(
        [
            "",
            "### Three Mixed-Sign Manual Stations (Negative Readings Present)",
            "| Station ID | District | Obs | Neg Count | Min (m) | Max (m) | Zero % |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in neg_man.iterrows():
        lines.append(
            f"| `{r['station_id']}` | {r['district']} | {r['n_obs']} | {r['n_neg']} | {r['wl_min_m']} | {r['wl_max_m']} | {r['zero_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 5. Key Findings Across Investigations (Tasks 1–4)",
            "",
            f"- **Zero Readings (`manual`):** `{z['total_zero_records']:,}` / `{z['total_records']:,}` (`{z['zero_pct_overall']}%`). Concentrated heavily in `2007–2014` (`63.4%–67.7%` per year), dropping to `0.0%` in `2017` and `0.22%` in `2020`, while flat across calendar months (`44.3%–49.3%`). `568` stations have consecutive zero/non-zero jumps `> 10 m` (`1,918` total transitions `> 10 m`).",
            f"- **Sign Conventions (`telemetry`):** `RL_MSL` is 100% null; measurement datum/sign is unverified. `TSGWD_1155` stays between `+28.8` and `+29.3 m` through `2020-12-28T12:38:00`, drops `-34.751 m` in 20 minutes to `-5.551 m` (`12:58:00`), and ranges down to `-13.312 m` through `2020-12-31`.",
            "- **Matching Station IDs (`16` shared):** Exact `0.0 km` coordinates and matching districts/tehsils, but **0 overlapping calendar months** (`manual` ends `2020-01-22`, main `telemetry` begins `2020-09-07` except older 1999–2006 fragments) and divergent numeric ranges (`TSGWD_1315/1778/3080` sit at `30.3–31.4 m` in telemetry vs. `1.78–20.45 m` non-zero manual). Records must **not** be merged.",
            "- **Telemetry Sampling:** `3,746` regular 6-hourly readings, `76` sub-hourly (`<1h`, including 1-minute commissioning bursts), `22` `1h–5.75h`, `1` `6.25h–24h`, `4` large gaps (`>24h`, up to `54,756h`). `5` stations have `< 24` observations.",
        ]
    )

    (TELANGANA_REPORTS_DIR / "station_reliability_report.md").write_text("\n".join(lines), encoding="utf-8")

    # 2. Model D Readiness Assessment (Task 6)
    md_lines = [
        "# AQUATRACE — Model D Readiness Assessment for Real Telangana Data",
        "",
        "> **Scope:** Inspection of existing Model D (`src/training/train_seasonal.py`, `src/evaluation/evaluate_seasonal.py`, `models/seasonal_model.pkl`) against the verified quality of the real Telangana datasets. No models were trained or modified.",
        "",
        "## 1. Existing Model D Implementation Specifications",
        "",
        "- **Primary Class:** `SeasonalRegionalAnalyzer` (`models/seasonal_model.pkl`, `src/training/train_seasonal.py`).",
        "- **Expected Input Columns for `SeasonalRegionalAnalyzer.predict(df)`:**",
        "  - `window_valid_obs` (valid daily readings in trailing 21-day window)",
        "  - `nearby_well_count` (count of valid peer wells in same region)",
        "  - `local_anomaly_m` (`resting_water_level_m - baseline_resting_water_depth_m`)",
        "  - `peer_anomaly_m` (`nearby_well_average_depth_m - peer_baseline_avg_m`)",
        "  - `local_vs_peer_excess_m` (`local_anomaly_m - peer_anomaly_m`)",
        "  - `well_theil_sen_slope`, `well_mk_p_value` (21-day trailing `safe_theil_sen_slope` and `mann_kendall_test`)",
        "  - `peer_theil_sen_slope`, `peer_mk_p_value` (21-day trailing peer slope and Mann-Kendall p-value)",
        "  - `regional_groundwater_trend_m` (7-day rolling regional median anomaly)",
        "  - `cumulative_30_day_rainfall_mm` (trailing 30-day rainfall sum)",
        f"- **Comparison GBDT Features (`GB_COMPARE_*`):** `{GB_COMPARE_NUM_FEATURES + GB_COMPARE_CAT_FEATURES}`.",
        f"- **Outputs:** `{SEASONAL_OUTPUT_CLASSES}`.",
        "- **Minimum Observation & Sufficiency Rules:** Requires `window_valid_obs >= 10` (within a **21-day daily window**) AND `nearby_well_count >= 4` AND non-null `local_anomaly_m` and `peer_anomaly_m`; otherwise outputs `INSUFFICIENT_EVIDENCE`.",
        "- **Rainfall Dependency:** Compares `cumulative_30_day_rainfall_mm` against `dry_30d_rainfall_mm` (`1.6 * dry_30d_rainfall_mm` gating significant peer trend classification).",
        "",
        "## 2. Critical Compatibility Gaps with Real Telangana Data",
        "",
        "1. **Temporal Cadence Mismatch (21-Day Daily Window vs. ~31-Day Monthly Manual Readings):**",
        "   - Existing `build_seasonal_analysis_frame(window_days=21)` assumes **daily** observations. On `telangana_manual_clean.csv` (`~31-day` median spacing), a 21-day window contains `0` or `1` observation (`window_valid_obs <= 1 < 10`), causing Model D to classify **100% of manual rows as `INSUFFICIENT_EVIDENCE`** unless adapted to a multi-month/seasonal window (e.g., 12–24 monthly observations).",
        "2. **Absence of Documented Rainfall Data:**",
        "   - Neither Telangana groundwater CSV contains rainfall (`daily_rainfall_mm` / `cumulative_30_day_rainfall_mm`). **Do not** substitute synthetic rainfall or fabricated district averages; Model D's rainfall gating must either be disabled (`None`/optional) or backed by an external, documented IMD/Telangana district rainfall dataset.",
        "3. **Unverified Sign Conventions & Zero-Reading Inflation Prevent Naive Median Normalization:**",
        "   - In `telangana_manual_clean.csv`, normalizing each station against its own median is unsafe when `47.05%` of values are `0.0` (including `6` all-zero stations and `568` stations with `> 10 m` jumps to/from `0.0`) because `median` itself shifts to `0.0` on stations with `> 50%` zeros.",
        "   - In `telangana_telemetry_clean.csv`, stations use conflicting signs (`8` negative-only, `6` positive-only, `1` mixed `TSGWD_1155`) and only cover ~90 days in late 2020 across `10` districts (`1–3` stations per district, failing `nearby_well_count >= 4`!).",
        "4. **Synthetic Threshold Calibration:**",
        "   - Existing thresholds (`local_excess_threshold_m = 1.10 m`, `regional_anomaly_threshold_m = 1.25 m`, `dry_30d_rainfall_mm`) were calibrated on synthetic positive depths (`water_level_depth_m` where larger = deeper). Applying positive-depth thresholds to negative-sign stations reverses the physical meaning of decline!",
        "",
        "## 3. Which Real Telangana Stations Can Be Used Without Unsupported Assumptions",
        "",
        f"- **Immediately Usable (Strict Subset — `133` Manual Stations):** The `{int((man_rel['quality_category'] == 'Suitable for analysis').sum())}` manual stations categorized as **`Suitable for analysis`** (`0%` exact zeros, `0` negative readings, `136–153` monthly observations across `2007–2020`, consistent positive scale) can support monthly/seasonal and yearly Theil-Sen / Mann-Kendall trend evaluation **without** normalizing away zeros or guessing signs.",
        f"- **Conditionally Usable After Telangana GWD Confirmation (`882` Manual Stations):** The `{int((man_rel['quality_category'] == 'Suitable with caution').sum())}` manual stations with partial exact-`0.0` runs (especially `2017–2020` where zeros drop to `0%–9.7%`) can be evaluated once GWD confirms whether `0.0` encodes missing/dry readings.",
        "- **Currently Blocked (`9` Manual + All `16` Telemetry Stations for Model D):** `9` manual stations (`6` all-zero, `3` negative) and all `16` telemetry stations (`5` `<24` obs, `8` negative/mixed/zero unverified convention, and `3` positive-only covering only ~3 months with `<4` district peers) cannot be used for Model D regional peer analysis without unsupported assumptions.",
    ]
    (TELANGANA_REPORTS_DIR / "model_d_readiness_assessment.md").write_text("\n".join(md_lines), encoding="utf-8")


if __name__ == "__main__":
    generate_reports()
    print("Generated station_reliability_report.md and model_d_readiness_assessment.md")
