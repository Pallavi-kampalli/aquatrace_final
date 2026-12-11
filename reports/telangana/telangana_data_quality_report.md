# AQUATRACE — Real Telangana Groundwater Data Quality Report

> **Provenance Notice:** The datasets audited here are **REAL** Telangana Ground Water Department (`Telangana GW`) observations (`data_source = REAL_TELANGANA_GWD`). They are stored completely separately from AQUATRACE's `SYNTHETIC` datasets and contain **no** pump current, voltage, runtime, extraction volume, or illegal-extraction labels.

## 1. Dataset Descriptions & Standardized Schema

- **Manual Dataset (`gwl_manual_quarterly_telangana-gw_ts_1991_2020.csv`):** Historical manual piezometer/well readings across `1,024` stations in `33` districts (`2007–2020`), stored in column `Groundwater Level Quarterly Manual (meter)`. Cleaned output: `data/real_telangana/processed/telangana_manual_clean.csv`.
- **Telemetry Dataset (`gwl_tel_6_hourly_telangana-gw_ts_1991_2020.csv`):** Automated digital water-level recorder (DWLR) telemetry across `16` stations in `10` districts, stored in column `Groundwater Level Telemetry Quadridaily (meter)`. Cleaned output: `data/real_telangana/processed/telangana_telemetry_clean.csv`.
- **Standardized Schema (14 columns, kept separate per dataset):** `station_id, agency, state, district, tehsil, block, village, latitude, longitude, timestamp, water_level_m, source_type, source_frequency, data_source`.

## 2. Coverage & Summary Statistics

| Metric | Manual Dataset | Telemetry Dataset |
|---|---:|---:|
| Raw / Cleaned Row Count | 153,621 / 153,621 | 3,865 / 3,865 |
| Unique Stations | 1,024 | 16 |
| Unique Districts | 33 | 10 |
| Earliest Timestamp | `2007-05-01T00:00:00` | `1999-11-30T00:00:00` |
| Latest Timestamp | `2020-01-22T00:00:00` | `2020-12-31T21:00:00` |
| Invalid / Unparsed Timestamps | 0 | 0 |
| Valid Lat/Lon Rows | 152,752 / 153,621 | 3,865 / 3,865 |
| Lat Range | 15.896441 to 19.83196 | 16.591944 to 18.483056 |
| Lon Range | 77.319826 to 81.18 | 77.651944 to 80.27 |

## 3. Actual Sampling Frequencies (Verified vs. Labelled)

### Manual Dataset (Labelled *Quarterly*, Actually Predominantly *Monthly*)
- **Median interval across all 1,024 stations:** `31.0 days` (`744.0 hours`; p25 = `720.0h`, p75 = `744.0h`, min = `288.0h`, max = `10656.0h`).
- **Observed interval breakdown (`152,597` intervals):**
  - `25d_to_35d (~monthly)`: `147,470` (96.64%)
  - `36d_to_74d`: `2,838` (1.86%)
  - `2d_to_24d`: `2,048` (1.34%)
  - `>110d (multi_quarter_or_gap)`: `227` (0.15%)
  - `75d_to_110d (~quarterly)`: `14` (0.01%)
- **Stations with < 12 observations:** `0` (min = `136`, median = `153.0`, max = `153`).

### Telemetry Dataset (Labelled *6-Hourly*)
- **Median interval:** `6.0 hours` (`0.25 days`; min = `0.0167h` [1 min], max = `54756.0h` [~6.25-year gap from a single `1999-11-30` timestamp]).
- **Observed interval breakdown (`3,849` intervals):**
  - `6h (nominal_6_hourly)`: `3,746` (97.32%)
  - `<1h (sub_hourly)`: `76` (1.97%)
  - `1h_to_23h`: `23` (0.60%)
  - `>110d (multi_quarter_or_gap)`: `2` (0.05%)
  - `25d_to_35d (~monthly)`: `1` (0.03%)
  - `36d_to_74d`: `1` (0.03%)
- **Stations with < 24 observations:** `5 / 16` (`TSGWD_1187, TSGWD_1193, TSGWD_1199, TSGWD_1457, TSGWD_1667`; min = `1` obs, median = `313.5`, max = `433`).

## 4. Missing-Value, Duplicate & Outlier Audit

### Missing Values & Placeholders
- **Manual Raw -> Cleaned:** `RL_MSL` is 100% null (`153,621` rows; dropped in standardized schema). `Latitude`/`Longitude` are missing in `869` rows (`6` stations; left null, never invented). Placeholder `'-'` occurred in `Block` and `Village` (`117,161` rows) and in `River`/`Basin` hierarchy (`153,621` rows); converted transparently to `NaN` in `block` and `village`.
- **Telemetry Raw -> Cleaned:** `0` missing values in coordinates or groundwater readings; `RL_MSL` is 100% null; `River`/`Basin` hierarchy had `3,865` `'-'` placeholders.

### Duplicates
- **Manual:** Exact full-row duplicates = `0`, content duplicates (excl. `SlNo`) = `0`, `(station_id, timestamp)` duplicates = `0`.
- **Telemetry:** Exact full-row duplicates = `0`, content duplicates (excl. `SlNo`) = `0`, `(station_id, timestamp)` duplicates = `0`.

### Groundwater-Level Distributions, Outliers & Sign Conventions
- **Manual (`water_level_m`):** Min = `-0.73 m`, Median = `2.21 m`, Mean = `5.9453 m`, Max = `68.4 m`, Std = `7.8928 m`.
  - Exact `0.0 m` readings: **`72,273` (`47.05%`)**; `6` stations are 100% zero. Likely reflects unrecorded/dry/zero-padded entries in source exports—preserved unmodified until field datum verification.
  - Negative values: `5` (`min = -0.73 m`, `3` mixed-sign stations). IQR outliers (`[-15.195, 25.325] m`): `4,447`; consecutive jumps `> 10 m`: `2,889` (retained & documented).
- **Telemetry (`water_level_m`):** Min = `-21.812 m`, Median = `-1.159 m`, Mean = `8.6656 m`, Max = `31.4 m`, Std = `18.3545 m`.
  - **Mixed sign conventions across stations:** `8` negative-only stations (`2,311` readings, e.g. `-21.812 m`), `6` positive-only stations (`1,553` readings, e.g. `+31.4 m`), `1` mixed-sign station (`TSGWD_1155`: `+29.3 m` to `-13.312 m`), `1` all-zero station (`TSGWD_1457`, 1 row). Preserved unmodified.

## 5. Cross-Dataset Station Comparison & Limitations
- All `16` telemetry `station_id` values also appear in the manual dataset with identical `(latitude, longitude)` (`distance_km = 0.0`), but exhibit **different sign conventions and baseline levels** (e.g., `TSGWD_1380` manual `[0.00, 25.15] m` vs. telemetry `[-21.812, -15.14] m`). Therefore, the two cleaned datasets are **strictly kept separate** and never merged into one series.
- **Key Limitations:** No pump status/current/runtime/flow volume; no illegal-extraction labels; 47.05% exact-`0.0` entries in manual data; mixed sign conventions in telemetry; 5/16 telemetry stations have `< 24` readings; `RL_MSL` is absent throughout.

## 6. Recommended Uses
- **Manual Dataset (`telangana_manual_clean.csv`):** Multi-year (`2007–2020`) district-level seasonal groundwater cycles, Mann-Kendall/Theil-Sen long-term regional trends across 33 Telangana districts, and leave-one-out regional peer baselines (after filtering or flagging exact-`0.0` non-readings).
- **Telemetry Dataset (`telangana_telemetry_clean.csv`):** Exploratory sub-daily water-level fluctuation checks and sensor-continuity/sign-convention validation on the 11 stations with `>= 24` readings (late 2020), never as labelled pumping-event ground truth.