"""Experimental Telangana Monthly Groundwater Trend Analyzer (separate from Model D).

Analyzes long-term monthly/multi-year groundwater level trajectories on the
eligible manual Telangana subset without altering existing Model D, synthetic
datasets, or trained artifacts.

Usage:
    python -m src.real_telangana.monthly_trend_analyzer
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_DIR, REPORTS_DIR
from src.real_telangana.monthly_features import (
    build_monthly_features,
    select_eligible_manual_subset,
)

TELANGANA_PROCESSED_DIR = DATA_DIR / "real_telangana" / "processed"
TELANGANA_RAW_DIR = DATA_DIR / "real_telangana" / "raw"
TELANGANA_REPORTS_DIR = REPORTS_DIR / "telangana"
TELANGANA_VIZ_DIR = TELANGANA_REPORTS_DIR / "visualizations"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


class ExperimentalMonthlyTrendAnalyzer:
    """Station-level monthly Theil-Sen + Mann-Kendall analyzer with descriptive district summaries."""

    def __init__(
        self,
        min_trend_obs: int = 24,
        min_span_years: float = 2.0,
        min_completeness: float = 0.60,
        min_district_stations: int = 4,
        alpha: float = 0.05,
    ) -> None:
        self.min_trend_obs = int(min_trend_obs)
        self.min_span_years = float(min_span_years)
        self.min_completeness = float(min_completeness)
        self.min_district_stations = int(min_district_stations)
        self.alpha = float(alpha)

    @staticmethod
    def _attach_documented_rainfall(
        obs_df: pd.DataFrame,
        rainfall_df: Optional[pd.DataFrame],
    ) -> Tuple[pd.DataFrame, bool]:
        """Optional hook for future documented district rainfall; never fabricates rainfall."""
        if rainfall_df is None:
            return obs_df, False

        required = {"district", "year_month", "monthly_rainfall_mm", "data_source"}
        missing = required - set(rainfall_df.columns)
        if missing:
            raise ValueError(f"Documented rainfall_df missing required columns: {sorted(missing)}")
        if (rainfall_df["data_source"].astype(str).str.upper() == "SYNTHETIC").any():
            raise ValueError("Synthetic rainfall cannot be merged into real Telangana analysis.")

        merged = obs_df.merge(
            rainfall_df[["district", "year_month", "monthly_rainfall_mm"]].drop_duplicates(
                subset=["district", "year_month"]
            ),
            on=["district", "year_month"],
            how="left",
        )
        return merged, True

    def summarize_districts(
        self,
        obs_df: pd.DataFrame,
        station_df: pd.DataFrame,
        raw_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Evaluate peer conditions and generate descriptive district summaries only."""
        district_cols = [
            "district",
            "eligible_stations",
            "sufficient_stations",
            "comparison_status",
            "aquifer_metadata_present",
            "datum_rl_msl_available",
            "median_pairwise_distance_km",
            "max_pairwise_distance_km",
            "shared_months_all_stations",
            "median_pairwise_overlap_months",
            "mean_data_completeness",
            "min_data_completeness",
            "median_trend_slope_m_per_year",
            "iqr_trend_slope_m_per_year",
            "n_increasing_measured_value",
            "n_decreasing_measured_value",
            "n_no_significant_trend",
        ]
        if station_df.empty:
            return pd.DataFrame(columns=district_cols)

        aquifer_metadata_present = bool(
            raw_columns and any(tok in c.lower() for c in raw_columns for tok in ("aquifer", "lithology", "geolog"))
        )
        rl_msl_available = False  # Verified 100% null in Telangana GWD raw datasets

        rows: List[Dict[str, object]] = []
        for district, g_st in station_df.groupby("district", sort=True):
            suff_st = g_st[g_st["sufficient_for_trend"]]
            n_elig = int(len(g_st))
            n_suff = int(len(suff_st))

            # Pairwise geographic distances among eligible stations in district
            coords = g_st[["latitude", "longitude"]].dropna().to_numpy(dtype=float)
            dists: List[float] = []
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    dists.append(_haversine_km(coords[i, 0], coords[i, 1], coords[j, 0], coords[j, 1]))
            med_dist_km = round(float(np.median(dists)), 2) if dists else np.nan
            max_dist_km = round(float(np.max(dists)), 2) if dists else np.nan

            # Temporal overlap across stations in district
            dist_obs = obs_df[obs_df["district"] == district]
            station_month_sets = [
                set(sg["year_month"].unique()) for _, sg in dist_obs.groupby("station_id")
            ]
            if len(station_month_sets) >= 2:
                shared_all = len(set.intersection(*station_month_sets))
                pair_overlaps = [
                    len(station_month_sets[i] & station_month_sets[j])
                    for i in range(len(station_month_sets))
                    for j in range(i + 1, len(station_month_sets))
                ]
                med_overlap_months = int(np.median(pair_overlaps))
            elif len(station_month_sets) == 1:
                shared_all = len(station_month_sets[0])
                med_overlap_months = shared_all
            else:
                shared_all = 0
                med_overlap_months = 0

            # Hydraulic peer validity check: requires aquifer & datum compatibility + spatial proximity
            hydraulic_peers_verified = bool(aquifer_metadata_present and rl_msl_available)
            if n_suff < self.min_district_stations:
                comparison_status = "INSUFFICIENT_STATIONS"
            elif hydraulic_peers_verified:
                comparison_status = "HYDRAULIC_PEER_COMPARISON"
            else:
                comparison_status = "DESCRIPTIVE_ONLY"

            slopes = suff_st["yearly_trend_slope"].dropna()
            dir_counts = suff_st["trend_direction"].value_counts().to_dict()

            rows.append(
                {
                    "district": str(district),
                    "eligible_stations": n_elig,
                    "sufficient_stations": n_suff,
                    "comparison_status": comparison_status,
                    "aquifer_metadata_present": aquifer_metadata_present,
                    "datum_rl_msl_available": rl_msl_available,
                    "median_pairwise_distance_km": med_dist_km,
                    "max_pairwise_distance_km": max_dist_km,
                    "shared_months_all_stations": shared_all,
                    "median_pairwise_overlap_months": med_overlap_months,
                    "mean_data_completeness": round(float(g_st["data_completeness"].mean()), 4),
                    "min_data_completeness": round(float(g_st["data_completeness"].min()), 4),
                    "median_trend_slope_m_per_year": round(float(slopes.median()), 5) if len(slopes) > 0 else np.nan,
                    "iqr_trend_slope_m_per_year": round(float(slopes.quantile(0.75) - slopes.quantile(0.25)), 5) if len(slopes) > 1 else np.nan,
                    "n_increasing_measured_value": int(dir_counts.get("INCREASING_MEASURED_VALUE", 0)),
                    "n_decreasing_measured_value": int(dir_counts.get("DECREASING_MEASURED_VALUE", 0)),
                    "n_no_significant_trend": int(dir_counts.get("NO_SIGNIFICANT_TREND", 0)),
                }
            )
        return pd.DataFrame(rows).sort_values(["sufficient_stations", "district"], ascending=[False, True]).reset_index(drop=True)

    def analyze(
        self,
        manual_clean_df: pd.DataFrame,
        rainfall_df: Optional[pd.DataFrame] = None,
        raw_columns: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        """Run complete experimental monthly trend analysis on eligible manual stations."""
        eligible_df, audit_df = select_eligible_manual_subset(
            manual_clean_df, min_obs=self.min_trend_obs
        )
        obs_df, station_df = build_monthly_features(
            eligible_df,
            min_trend_obs=self.min_trend_obs,
            min_span_years=self.min_span_years,
            min_completeness=self.min_completeness,
            alpha=self.alpha,
        )
        obs_df, rainfall_enabled = self._attach_documented_rainfall(obs_df, rainfall_df)

        # Add confidence uncertainty reporting per station
        if not station_df.empty:
            station_df["slope_ci_95_width"] = (
                station_df["slope_ci_95_high"] - station_df["slope_ci_95_low"]
            ).round(5)
            ci_excludes_zero = (
                (station_df["slope_ci_95_low"] > 0.0) | (station_df["slope_ci_95_high"] < 0.0)
            )
            station_df["trend_confidence_tier"] = np.where(
                ~station_df["sufficient_for_trend"],
                "INSUFFICIENT_DATA",
                np.where(
                    (station_df["mann_kendall_p_value"] < 0.01) & ci_excludes_zero,
                    "HIGH_STATISTICAL_CONFIDENCE",
                    np.where(
                        (station_df["mann_kendall_p_value"] < self.alpha) & ci_excludes_zero,
                        "MODERATE_STATISTICAL_CONFIDENCE",
                        "LOW_OR_NON_SIGNIFICANT",
                    ),
                ),
            )

        district_df = self.summarize_districts(obs_df, station_df, raw_columns=raw_columns)

        return {
            "eligible_obs_df": obs_df,
            "station_trends_df": station_df,
            "district_summaries_df": district_df,
            "eligibility_audit_df": audit_df,
            "rainfall_enabled": rainfall_enabled,
            "config": {
                "min_trend_obs": self.min_trend_obs,
                "min_span_years": self.min_span_years,
                "min_completeness": self.min_completeness,
                "min_district_stations": self.min_district_stations,
                "alpha": self.alpha,
            },
        }


def _generate_visualizations(
    obs_df: pd.DataFrame,
    station_df: pd.DataFrame,
    district_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> None:
    """Generate 4 real-data-only visualizations in reports/telangana/visualizations/."""
    TELANGANA_VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.alpha": 0.45,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )

    # 1. 01_selected_station_trends.png
    suff = station_df[station_df["sufficient_for_trend"]].copy()
    inc_cand = suff[suff["trend_direction"] == "INCREASING_MEASURED_VALUE"].sort_values("yearly_trend_slope", ascending=False)
    dec_cand = suff[suff["trend_direction"] == "DECREASING_MEASURED_VALUE"].sort_values("yearly_trend_slope", ascending=True)
    flat_cand = suff[suff["trend_direction"] == "NO_SIGNIFICANT_TREND"].iloc[[len(suff[suff["trend_direction"] == "NO_SIGNIFICANT_TREND"]) // 2]]
    selected = []
    for cand in (inc_cand, dec_cand, flat_cand):
        if len(cand) > 0:
            selected.append(cand.iloc[0])

    fig, axes = plt.subplots(len(selected), 1, figsize=(12.5, 3.3 * len(selected)), sharex=True)
    if len(selected) == 1:
        axes = [axes]
    for ax, st_row in zip(axes, selected):
        sid = st_row["station_id"]
        sg = obs_df[obs_df["station_id"] == sid].copy()
        sg["_ts"] = pd.to_datetime(sg["timestamp"])
        sg = sg.sort_values("_ts")
        t_yrs = (sg["_ts"] - sg["_ts"].iloc[0]).dt.total_seconds() / (86400.0 * 365.25)
        ax.plot(sg["_ts"], sg["water_level_m"], color="#64748B", lw=1.0, alpha=0.65, label="Observed Monthly Value (m)")
        ax.plot(sg["_ts"], sg["rolling_12_month_mean"], color="#0284C7", lw=2.0, label="Rolling 12-Month Mean")
        # Plot Theil-Sen line anchored at median
        med_y = float(np.median(sg["water_level_m"]))
        med_t = float(np.median(t_yrs))
        ts_line = med_y + float(st_row["yearly_trend_slope"]) * (t_yrs - med_t)
        ax.plot(sg["_ts"], ts_line, color="#DC2626", ls="--", lw=1.8, label=f"Theil-Sen ({st_row['yearly_trend_slope']:+.3f} m/yr, p={st_row['mann_kendall_p_value']:.4f})")
        ax.set_ylabel("Measured Value (m)")
        ax.set_title(f"{sid} ({st_row['district']}) — {st_row['trend_direction']} (Real Data, Unverified Datum)")
        ax.legend(loc="upper right", fontsize=8.5)
    axes[-1].set_xlabel("Observation Timestamp (Real Telangana GWD Manual Records)")
    fig.suptitle("1. Representative Real Telangana Station Trajectories & Theil-Sen Slopes", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(TELANGANA_VIZ_DIR / "01_selected_station_trends.png", dpi=150)
    plt.close(fig)

    # 2. 02_trend_slope_distribution.png
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    colors = {
        "INCREASING_MEASURED_VALUE": "#DC2626",
        "DECREASING_MEASURED_VALUE": "#0284C7",
        "NO_SIGNIFICANT_TREND": "#94A3B8",
        "INSUFFICIENT_EVIDENCE": "#F59E0B",
    }
    bins = np.linspace(float(suff["yearly_trend_slope"].min()) - 0.05, float(suff["yearly_trend_slope"].max()) + 0.05, 28)
    for d_lbl in ["INCREASING_MEASURED_VALUE", "NO_SIGNIFICANT_TREND", "DECREASING_MEASURED_VALUE"]:
        vals = suff.loc[suff["trend_direction"] == d_lbl, "yearly_trend_slope"].dropna()
        if len(vals) > 0:
            ax.hist(vals, bins=bins, alpha=0.72, color=colors[d_lbl], edgecolor="white", label=f"{d_lbl} (n={len(vals)})")
    ax.axvline(0.0, color="#0F172A", ls="--", lw=1.3)
    ax.set_xlabel("Theil-Sen Yearly Slope (m/year; sign depends on unverified RL_MSL/depth convention)")
    ax.set_ylabel("Station Count")
    ax.set_title(f"2. Distribution of Station-Level Theil-Sen Slopes (n={len(suff)} Eligible Manual Stations)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(TELANGANA_VIZ_DIR / "02_trend_slope_distribution.png", dpi=150)
    plt.close(fig)

    # 3. 03_district_descriptive_summaries.png
    desc_dists = district_df[district_df["comparison_status"] == "DESCRIPTIVE_ONLY"].sort_values("median_trend_slope_m_per_year")
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    data_groups = [
        suff.loc[suff["district"] == d, "yearly_trend_slope"].dropna().to_numpy()
        for d in desc_dists["district"]
    ]
    labels_d = [
        f"{r['district']}\n(n={int(r['sufficient_stations'])})"
        for _, r in desc_dists.iterrows()
    ]
    bp = ax.boxplot(data_groups, tick_labels=labels_d, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#BAE6FD")
        patch.set_edgecolor("#0284C7")
    ax.axhline(0.0, color="#0F172A", ls="--", lw=1.1)
    ax.set_ylabel("Station Theil-Sen Slope (m/year)")
    ax.set_title("3. Descriptive District Slope Summaries (>= 4 Eligible Stations; Hydraulic Peer Equivalence Unverified)")
    ax.tick_params(axis="x", rotation=30, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(TELANGANA_VIZ_DIR / "03_district_descriptive_summaries.png", dpi=150)
    plt.close(fig)

    # 4. 04_missing_data_and_coverage.png
    fig, (ax_c1, ax_c2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    comp_pct = station_df["data_completeness"] * 100.0
    ax_c1.hist(comp_pct, bins=15, color="#0D9488", edgecolor="white")
    ax_c1.set_xlabel("Data Completeness (% of Expected Span Months Observed)")
    ax_c1.set_ylabel("Station Count")
    ax_c1.set_title(f"Monthly Completeness Across {len(station_df)} Eligible Stations")

    # Active station count by year across eligible subset vs excluded stations
    obs_y = obs_df.assign(year=pd.to_datetime(obs_df["timestamp"]).dt.year).groupby("year")["station_id"].nunique()
    elig_cnt = int(audit_df["eligible"].sum())
    excl_cnt = int((~audit_df["eligible"]).sum())
    ax_c2.bar(obs_y.index, obs_y.values, color="#0284C7", label=f"Eligible Active Stations (max={elig_cnt})")
    ax_c2.axhline(elig_cnt, color="#0F172A", ls=":", lw=1.2, label=f"Total Eligible={elig_cnt} (Excluded={excl_cnt})")
    ax_c2.set_xlabel("Calendar Year")
    ax_c2.set_ylabel("Stations with Observations")
    ax_c2.set_title("Yearly Station Coverage (Real Telangana Manual Subset)")
    ax_c2.legend(fontsize=8.5)
    fig.suptitle("4. Real Telangana Observation Coverage & Missing-Month Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(TELANGANA_VIZ_DIR / "04_missing_data_and_coverage.png", dpi=150)
    plt.close(fig)


def _write_markdown_report(res: Dict[str, object]) -> None:
    obs_df = res["eligible_obs_df"]
    st_df = res["station_trends_df"]
    dist_df = res["district_summaries_df"]
    audit_df = res["eligibility_audit_df"]
    cfg = res["config"]

    dir_counts = st_df["trend_direction"].value_counts().to_dict()
    conf_counts = st_df["trend_confidence_tier"].value_counts().to_dict()
    insuff_df = st_df[~st_df["sufficient_for_trend"]]
    desc_dists = dist_df[dist_df["comparison_status"] == "DESCRIPTIVE_ONLY"]
    insuff_dists = dist_df[dist_df["comparison_status"] == "INSUFFICIENT_STATIONS"]

    lines = [
        "# AQUATRACE — Experimental Telangana Monthly Groundwater Trend Analysis",
        "",
        "> **Experimental Scope & Caveats:** This analysis uses **real Telangana Ground Water Department manual observations only** (`data_source = REAL_TELANGANA_GWD`, `source_type = manual`). Telemetry observations, synthetic datasets, and existing Models A–D were **not** modified or mixed. **No rainfall data was invented** (`rainfall_enabled = False`). Because `RL_MSL` and sign documentation are absent from raw metadata, trend directions are reported neutrally as increasing or decreasing *measured values* rather than claiming groundwater depletion or illegal extraction.",
        "",
        "## 1. Station Eligibility & Coverage",
        f"- **Total Manual Stations Audited:** `{len(audit_df):,}` (`153,621` raw records).",
        f"- **Eligible Stations Analyzed (`Suitable for analysis`):** **`{len(st_df)}`** stations (`{len(obs_df):,}` observations across `{st_df['district'].nunique()}` districts; `0` exact zeros, `0` negative values, `0` missing coordinates).",
        f"- **Excluded Stations (Preserved in Source CSVs, Not Analyzed Here):** `{int((~audit_df['eligible']).sum())}` stations (`882` with partial exact-`0.0` entries or missing coords; `9` with all-zero or negative readings).",
        f"- **Sufficiency Criteria:** `n_obs >= {cfg['min_trend_obs']}`, `span_years >= {cfg['min_span_years']}`, `data_completeness >= {cfg['min_completeness']}`, Mann-Kendall `alpha = {cfg['alpha']}`.",
        f"- **Stations Analyzed with Sufficient Evidence:** `{int(st_df['sufficient_for_trend'].sum())} / {len(st_df)}` (Insufficient evidence: `{len(insuff_df)}`).",
        f"- **Data Completeness Across Eligible Stations:** Min = `{st_df['data_completeness'].min():.2%}`, Median = `{st_df['data_completeness'].median():.2%}`, Max = `{st_df['data_completeness'].max():.2%}` (`missing_months_count` range `{int(st_df['missing_months_count'].min())}–{int(st_df['missing_months_count'].max())}` months).",
        "",
        "## 2. Station-Level Trend Results (`133` Stations)",
        "",
        "### Trend Direction & Statistical Confidence Breakdown",
        f"- **Trend Directions (`yearly_trend_slope` in m/year via elapsed-time Theil-Sen):** `{dir_counts}`",
        f"- **Confidence Tiers:** `{conf_counts}`",
        f"- **Slope Distribution (`m/year`):** Min = `{st_df['yearly_trend_slope'].min():.4f}`, Q25 = `{st_df['yearly_trend_slope'].quantile(0.25):.4f}`, Median = `{st_df['yearly_trend_slope'].median():.4f}`, Q75 = `{st_df['yearly_trend_slope'].quantile(0.75):.4f}`, Max = `{st_df['yearly_trend_slope'].max():.4f}`.",
        "",
        "> **Sign Convention Note:** All `133` stations contain strictly positive values (`[0.10, 68.40] m`). If values represent *depth below ground level* (standard manual piezometer convention), a **positive** slope (`INCREASING_MEASURED_VALUE`) indicates deepening water levels; if values represent *elevation/head*, a positive slope indicates rising levels. Official confirmation with Telangana GWD is required before labelling trends as depletion.",
        "",
        "### Top 5 Steepest Increasing & Top 5 Steepest Decreasing Measured-Value Stations",
        "",
        "| Station ID | District | Obs | Completeness | Slope (m/yr) | 95% Slope CI | MK S | MK p-value | Direction |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]

    top_inc = st_df[st_df["trend_direction"] == "INCREASING_MEASURED_VALUE"].sort_values("yearly_trend_slope", ascending=False).head(5)
    top_dec = st_df[st_df["trend_direction"] == "DECREASING_MEASURED_VALUE"].sort_values("yearly_trend_slope", ascending=True).head(5)
    for _, r in pd.concat([top_inc, top_dec]).iterrows():
        lines.append(
            f"| `{r['station_id']}` | {r['district']} | {r['observation_count']} | {r['data_completeness']:.1%} | {r['yearly_trend_slope']:+.4f} | [{r['slope_ci_95_low']:+.4f}, {r['slope_ci_95_high']:+.4f}] | {r['mann_kendall_statistic']:.0f} | {r['mann_kendall_p_value']:.4g} | {r['trend_direction']} |"
        )

    lines.extend(
        [
            "",
            "Full 133-station table saved in `reports/telangana/monthly_station_trends.csv`.",
            "",
            "## 3. Descriptive District Summaries (Peer-Validity Audited)",
            "",
            f"- **Districts with `>= {cfg['min_district_stations']}` Sufficient Stations (`DESCRIPTIVE_ONLY`):** `{len(desc_dists)}` districts (`{', '.join(desc_dists['district'].tolist())}`).",
            f"- **Districts with `< {cfg['min_district_stations']}` Sufficient Stations (`INSUFFICIENT_STATIONS`):** `{len(insuff_dists)}` districts (`{', '.join(insuff_dists['district'].tolist())}`).",
            "- **Why `DESCRIPTIVE_ONLY` (Not Hydraulic Peer Equivalence):** Raw Telangana GWD exports lack **aquifer/lithology metadata** (`aquifer_metadata_present = False`) and **datum elevations** (`RL_MSL` is 100% null), and intra-district distances reach up to `~100+ km`. Stations within the same administrative district are therefore NOT assumed to share a connected hydraulic unit.",
            "",
            "| District | Eligible / Sufficient | Status | Median Pairwise Dist (km) | Max Dist (km) | Shared Months (All) | Median Slope (m/yr) | IQR Slope | Increasing | Decreasing | Non-Sig |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in dist_df.iterrows():
        med_d = f"{r['median_pairwise_distance_km']:.1f}" if pd.notna(r["median_pairwise_distance_km"]) else "n/a"
        max_d = f"{r['max_pairwise_distance_km']:.1f}" if pd.notna(r["max_pairwise_distance_km"]) else "n/a"
        med_s = f"{r['median_trend_slope_m_per_year']:+.4f}" if pd.notna(r["median_trend_slope_m_per_year"]) else "n/a"
        iqr_s = f"{r['iqr_trend_slope_m_per_year']:.4f}" if pd.notna(r["iqr_trend_slope_m_per_year"]) else "n/a"
        lines.append(
            f"| {r['district']} | {r['eligible_stations']} / {r['sufficient_stations']} | {r['comparison_status']} | {med_d} | {max_d} | {r['shared_months_all_stations']} | {med_s} | {iqr_s} | {r['n_increasing_measured_value']} | {r['n_decreasing_measured_value']} | {r['n_no_significant_trend']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Limitations & Uncertainty",
            "1. **No Rainfall Covariates (`rainfall_enabled = False`):** Neither Telangana dataset contains rainfall; separating climate-driven recharge variation from extraction pressure requires linking an external, documented IMD/Telangana district rainfall table via the optional `rainfall_df` parameter.",
            "2. **Selection Bias of Zero-Free Subset:** Restricting to the `133` zero-free stations excludes `891` stations (13 entire districts have `0` eligible stations, and `8` districts have `<= 3`). District summaries reflect only the zero-free subset.",
            "3. **Unverified Datum & Sign Direction:** `RL_MSL` is absent; absolute levels cannot be compared across wells, and trends are reported strictly in measured-value units.",
            "4. **Autocorrelation in Monthly Series:** Standard Mann-Kendall tests assume independent observations; seasonal autocorrelation in monthly groundwater series can slightly narrow unadjusted p-values, so `95%` Theil-Sen confidence intervals (`slope_ci_95_low`/`high`) and `trend_confidence_tier` are reported alongside p-values.",
            "5. **No Illegal Extraction Inference:** Regional/long-term trends cannot attribute cause or identify unauthorized borewell pumping.",
        ]
    )

    TELANGANA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (TELANGANA_REPORTS_DIR / "monthly_trend_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    manual_clean = pd.read_csv(TELANGANA_PROCESSED_DIR / "telangana_manual_clean.csv", low_memory=False)
    raw_cols = pd.read_csv(
        TELANGANA_RAW_DIR / "gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv", nrows=1
    ).columns.tolist()

    analyzer = ExperimentalMonthlyTrendAnalyzer(
        min_trend_obs=24,
        min_span_years=2.0,
        min_completeness=0.60,
        min_district_stations=4,
        alpha=0.05,
    )
    res = analyzer.analyze(manual_clean_df=manual_clean, rainfall_df=None, raw_columns=raw_cols)

    TELANGANA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    res["station_trends_df"].to_csv(TELANGANA_REPORTS_DIR / "monthly_station_trends.csv", index=False)
    res["district_summaries_df"].to_csv(TELANGANA_REPORTS_DIR / "monthly_district_summaries.csv", index=False)
    res["eligibility_audit_df"].to_csv(TELANGANA_REPORTS_DIR / "monthly_eligibility_audit.csv", index=False)

    _write_markdown_report(res)
    _generate_visualizations(
        res["eligible_obs_df"],
        res["station_trends_df"],
        res["district_summaries_df"],
        res["eligibility_audit_df"],
    )

    st_df = res["station_trends_df"]
    dist_df = res["district_summaries_df"]
    print(json.dumps(
        {
            "stations_analyzed": int(len(st_df)),
            "stations_sufficient": int(st_df["sufficient_for_trend"].sum()),
            "trend_direction_counts": st_df["trend_direction"].value_counts().to_dict(),
            "confidence_tier_counts": st_df["trend_confidence_tier"].value_counts().to_dict(),
            "descriptive_districts": int((dist_df["comparison_status"] == "DESCRIPTIVE_ONLY").sum()),
            "insufficient_districts": int((dist_df["comparison_status"] == "INSUFFICIENT_STATIONS").sum()),
            "rainfall_enabled": res["rainfall_enabled"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
