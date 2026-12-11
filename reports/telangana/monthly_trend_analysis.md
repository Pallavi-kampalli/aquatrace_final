# AQUATRACE — Experimental Telangana Monthly Groundwater Trend Analysis

> **Experimental Scope & Caveats:** This analysis uses **real Telangana Ground Water Department manual observations only** (`data_source = REAL_TELANGANA_GWD`, `source_type = manual`). Telemetry observations, synthetic datasets, and existing Models A–D were **not** modified or mixed. **No rainfall data was invented** (`rainfall_enabled = False`). Because `RL_MSL` and sign documentation are absent from raw metadata, trend directions are reported neutrally as increasing or decreasing *measured values* rather than claiming groundwater depletion or illegal extraction.

## 1. Station Eligibility & Coverage
- **Total Manual Stations Audited:** `1,024` (`153,621` raw records).
- **Eligible Stations Analyzed (`Suitable for analysis`):** **`133`** stations (`20,341` observations across `20` districts; `0` exact zeros, `0` negative values, `0` missing coordinates).
- **Excluded Stations (Preserved in Source CSVs, Not Analyzed Here):** `891` stations (`882` with partial exact-`0.0` entries or missing coords; `9` with all-zero or negative readings).
- **Sufficiency Criteria:** `n_obs >= 24`, `span_years >= 2.0`, `data_completeness >= 0.6`, Mann-Kendall `alpha = 0.05`.
- **Stations Analyzed with Sufficient Evidence:** `133 / 133` (Insufficient evidence: `0`).
- **Data Completeness Across Eligible Stations:** Min = `98.69%`, Median = `100.00%`, Max = `100.00%` (`missing_months_count` range `0–2` months).

## 2. Station-Level Trend Results (`133` Stations)

### Trend Direction & Statistical Confidence Breakdown
- **Trend Directions (`yearly_trend_slope` in m/year via elapsed-time Theil-Sen):** `{'INCREASING_MEASURED_VALUE': 64, 'NO_SIGNIFICANT_TREND': 51, 'DECREASING_MEASURED_VALUE': 18}`
- **Confidence Tiers:** `{'HIGH_STATISTICAL_CONFIDENCE': 68, 'LOW_OR_NON_SIGNIFICANT': 52, 'MODERATE_STATISTICAL_CONFIDENCE': 13}`
- **Slope Distribution (`m/year`):** Min = `-0.6868`, Q25 = `-0.0352`, Median = `0.0877`, Q75 = `0.2938`, Max = `1.9855`.

> **Sign Convention Note:** All `133` stations contain strictly positive values (`[0.10, 68.40] m`). If values represent *depth below ground level* (standard manual piezometer convention), a **positive** slope (`INCREASING_MEASURED_VALUE`) indicates deepening water levels; if values represent *elevation/head*, a positive slope indicates rising levels. Official confirmation with Telangana GWD is required before labelling trends as depletion.

### Top 5 Steepest Increasing & Top 5 Steepest Decreasing Measured-Value Stations

| Station ID | District | Obs | Completeness | Slope (m/yr) | 95% Slope CI | MK S | MK p-value | Direction |
|---|---|---:|---:|---:|---|---:|---:|---|
| `TSGWD_1157` | JANGAON | 153 | 100.0% | +1.9855 | [+1.6630, +2.3215] | 5828 | 0 | INCREASING_MEASURED_VALUE |
| `TSGWD_1646` | SANGA REDDY | 153 | 100.0% | +1.6107 | [+1.2231, +1.9908] | 4657 | 0 | INCREASING_MEASURED_VALUE |
| `TSGWD_1366` | MEDAK | 152 | 100.0% | +1.4941 | [+1.1976, +1.7611] | 4971 | 0 | INCREASING_MEASURED_VALUE |
| `TSGWD_1197` | KAMAREDDY | 153 | 100.0% | +1.0514 | [+0.8237, +1.2750] | 5312 | 0 | INCREASING_MEASURED_VALUE |
| `TSGWD_1654` | SANGA REDDY | 153 | 100.0% | +0.7819 | [+0.6415, +0.9142] | 5940 | 0 | INCREASING_MEASURED_VALUE |
| `TSGWD_1529` | NIRMAL | 153 | 100.0% | -0.6868 | [-0.9336, -0.4180] | -3052 | 1e-06 | DECREASING_MEASURED_VALUE |
| `TSGWD_1331` | MANCHERIAL | 153 | 100.0% | -0.6371 | [-0.7634, -0.5312] | -6546 | 0 | DECREASING_MEASURED_VALUE |
| `TSGWD_1545` | NIZAMABAD | 153 | 100.0% | -0.3426 | [-0.4699, -0.2001] | -2702 | 2e-05 | DECREASING_MEASURED_VALUE |
| `TSGWD_1068` | BHUPALPALLY | 153 | 100.0% | -0.3228 | [-0.4171, -0.2210] | -3666 | 0 | DECREASING_MEASURED_VALUE |
| `TSGWD_1025` | BHADRADRI | 153 | 100.0% | -0.3118 | [-0.5590, -0.0863] | -1739 | 0.006109 | DECREASING_MEASURED_VALUE |

Full 133-station table saved in `reports/telangana/monthly_station_trends.csv`.

## 3. Descriptive District Summaries (Peer-Validity Audited)

- **Districts with `>= 4` Sufficient Stations (`DESCRIPTIVE_ONLY`):** `12` districts (`NIZAMABAD, KAMAREDDY, WARANGAL RURAL, NIRMAL, KHAMMAM, MAHABUBABAD, JANGAON, BHADRADRI, MANCHERIAL, MEDAK, SIDDIPET, KUMURAM BHEEM`).
- **Districts with `< 4` Sufficient Stations (`INSUFFICIENT_STATIONS`):** `8` districts (`ADILABAD, BHUPALPALLY, SANGA REDDY, SURYAPET, YADADRI, MULUGU, NALGONDA, WARANGAL URBAN`).
- **Why `DESCRIPTIVE_ONLY` (Not Hydraulic Peer Equivalence):** Raw Telangana GWD exports lack **aquifer/lithology metadata** (`aquifer_metadata_present = False`) and **datum elevations** (`RL_MSL` is 100% null), and intra-district distances reach up to `~100+ km`. Stations within the same administrative district are therefore NOT assumed to share a connected hydraulic unit.

| District | Eligible / Sufficient | Status | Median Pairwise Dist (km) | Max Dist (km) | Shared Months (All) | Median Slope (m/yr) | IQR Slope | Increasing | Decreasing | Non-Sig |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NIZAMABAD | 18 / 18 | DESCRIPTIVE_ONLY | 30.1 | 74.4 | 151 | +0.0724 | 0.1396 | 5 | 1 | 12 |
| KAMAREDDY | 16 / 16 | DESCRIPTIVE_ONLY | 38.0 | 98.6 | 153 | +0.2869 | 0.3447 | 13 | 0 | 3 |
| WARANGAL RURAL | 16 / 16 | DESCRIPTIVE_ONLY | 27.4 | 59.4 | 153 | +0.0612 | 0.1905 | 6 | 3 | 7 |
| NIRMAL | 10 / 10 | DESCRIPTIVE_ONLY | 34.3 | 88.8 | 153 | +0.0314 | 0.2118 | 3 | 1 | 6 |
| KHAMMAM | 9 / 9 | DESCRIPTIVE_ONLY | 35.2 | 99.5 | 153 | +0.1058 | 0.1866 | 6 | 1 | 2 |
| MAHABUBABAD | 9 / 9 | DESCRIPTIVE_ONLY | 26.6 | 47.1 | 153 | +0.0225 | 0.2216 | 3 | 2 | 4 |
| JANGAON | 8 / 8 | DESCRIPTIVE_ONLY | 23.6 | 47.2 | 152 | +0.2901 | 0.5984 | 5 | 1 | 2 |
| BHADRADRI | 7 / 7 | DESCRIPTIVE_ONLY | 43.1 | 85.4 | 153 | +0.0742 | 0.3476 | 4 | 1 | 2 |
| MANCHERIAL | 5 / 5 | DESCRIPTIVE_ONLY | 38.2 | 60.9 | 153 | -0.0869 | 0.2413 | 0 | 3 | 2 |
| MEDAK | 5 / 5 | DESCRIPTIVE_ONLY | 36.9 | 64.9 | 152 | +0.4879 | 0.1300 | 5 | 0 | 0 |
| SIDDIPET | 5 / 5 | DESCRIPTIVE_ONLY | 32.5 | 52.4 | 153 | +0.1659 | 0.3610 | 3 | 2 | 0 |
| KUMURAM BHEEM | 4 / 4 | DESCRIPTIVE_ONLY | 19.2 | 31.0 | 153 | -0.0019 | 0.0244 | 0 | 0 | 4 |
| ADILABAD | 3 / 3 | INSUFFICIENT_STATIONS | 41.4 | 41.5 | 153 | -0.0470 | 0.0934 | 0 | 0 | 3 |
| BHUPALPALLY | 3 / 3 | INSUFFICIENT_STATIONS | 16.2 | 19.3 | 153 | -0.0670 | 0.1493 | 0 | 1 | 2 |
| SANGA REDDY | 3 / 3 | INSUFFICIENT_STATIONS | 21.9 | 27.8 | 153 | +0.7819 | 0.5725 | 3 | 0 | 0 |
| SURYAPET | 3 / 3 | INSUFFICIENT_STATIONS | 63.2 | 73.5 | 153 | +0.0092 | 0.2055 | 1 | 1 | 1 |
| YADADRI | 3 / 3 | INSUFFICIENT_STATIONS | 35.3 | 37.6 | 153 | +0.0584 | 0.4313 | 2 | 1 | 0 |
| MULUGU | 2 / 2 | INSUFFICIENT_STATIONS | 59.6 | 59.6 | 153 | +0.2768 | 0.0846 | 2 | 0 | 0 |
| NALGONDA | 2 / 2 | INSUFFICIENT_STATIONS | 74.3 | 74.3 | 153 | +0.0950 | 0.2141 | 1 | 0 | 1 |
| WARANGAL URBAN | 2 / 2 | INSUFFICIENT_STATIONS | 8.4 | 8.4 | 153 | +0.1711 | 0.0413 | 2 | 0 | 0 |

## 4. Limitations & Uncertainty
1. **No Rainfall Covariates (`rainfall_enabled = False`):** Neither Telangana dataset contains rainfall; separating climate-driven recharge variation from extraction pressure requires linking an external, documented IMD/Telangana district rainfall table via the optional `rainfall_df` parameter.
2. **Selection Bias of Zero-Free Subset:** Restricting to the `133` zero-free stations excludes `891` stations (13 entire districts have `0` eligible stations, and `8` districts have `<= 3`). District summaries reflect only the zero-free subset.
3. **Unverified Datum & Sign Direction:** `RL_MSL` is absent; absolute levels cannot be compared across wells, and trends are reported strictly in measured-value units.
4. **Autocorrelation in Monthly Series:** Standard Mann-Kendall tests assume independent observations; seasonal autocorrelation in monthly groundwater series can slightly narrow unadjusted p-values, so `95%` Theil-Sen confidence intervals (`slope_ci_95_low`/`high`) and `trend_confidence_tier` are reported alongside p-values.
5. **No Illegal Extraction Inference:** Regional/long-term trends cannot attribute cause or identify unauthorized borewell pumping.