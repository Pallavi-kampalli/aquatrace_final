# AQUATRACE — Telangana Station Reliability & Convention Report

> **Provenance & Confirmation Notice:** Derived from real Telangana Ground Water Department datasets (`data_source = REAL_TELANGANA_GWD`). Neither raw file contains populated `RL_MSL` metadata or documented sign/datum specifications; therefore, zero-reading causes and negative-vs-positive conventions remain **unverified** and must be confirmed with the Telangana Ground Water Department.

## 1. Classification Rules Used

| Quality Category | Telemetry Station Rules (`tel_6_hourly`) | Manual Station Rules (`manual_quarterly`) |
|---|---|---|
| **Suitable for analysis** | `n_obs >= 24`, `span_days >= 30`, consistent positive depth convention, zero sign flips, and multi-season coverage (none of the 16 telemetry stations currently meet multi-season coverage). | `n_obs >= 12`, `0%` exact zeros, `0` negative readings, `0` zero/non-zero jumps `> 10 m`, and valid coordinates. |
| **Suitable with caution** | `n_obs >= 24`, `span_days >= 30`, positive-only readings (`0` sign flips), but limited to ~3 months (late 2020) and unconfirmed sensor datum vs. manual depths (`30.3–31.4 m`). | `n_obs >= 12` with no negative readings and `< 100%` zeros, but contains partial exact-`0.0` readings, zero-to-nonzero jumps `> 10 m`, or missing coordinates. |
| **Insufficient data** | `n_obs < 24` OR `span_days < 30 days`. | `n_obs < 12` (currently `0` manual stations fall below 12 observations; min = `136`). |
| **Measurement convention unverified** | `n_obs >= 24` and `span_days >= 30`, but readings are `negative_only`, `mixed_sign`, or `all_zero` without official datum documentation. | `100%` zero readings (`6` stations) OR contains negative readings (`3` stations). |

## 2. Overall Station Reliability Summary

- **Telemetry Dataset (`16` stations):** {'Measurement convention unverified': 8, 'Insufficient data': 5, 'Suitable with caution': 3}
- **Manual Dataset (`1,024` stations):** {'Suitable with caution': 882, 'Suitable for analysis': 133, 'Measurement convention unverified': 9}
- Full station-by-station CSV tables are exported in `reports/telangana/telemetry_station_reliability.csv` and `reports/telangana/manual_station_reliability.csv`.

## 3. All 16 Telemetry Stations — Individual Reliability Table

| Station ID | District | Obs | Date Range | Sampling Frequency | Missing | Zero % | Neg % | Pos % | Sign Changes | Quality Category | Concerns | Seasonal Suitability | Anomaly Suitability |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| `TSGWD_1155` | JANGAON | 405 | 2020-09-29 to 2020-12-31 | 6h median (371 regular 6h, 28 <1h) | 0 | 0.00% | 6.17% | 93.83% | 1 | **Measurement convention unverified** | mixed sign / 1 sign flip(s); large jump (34.751 m); 28 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_1187` | KAMAREDDY | 7 | 1999-12-05 to 2006-09-05 | 6h median (3 regular 6h, 0 <1h) | 0 | 0.00% | 0.00% | 100.00% | 0 | **Insufficient data** | fewer than 24 obs (n=7); 2 gap(s) >24h (max 54756.0h) | Unsuitable (insufficient observations/span) | Unsuitable (insufficient observations) |
| `TSGWD_1189` | KAMAREDDY | 193 | 2020-10-14 to 2020-12-31 | 6h median (188 regular 6h, 2 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 1 gap(s) >24h (max 750.0h); 2 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_1193` | KAMAREDDY | 10 | 2020-12-29 to 2020-12-31 | 6h median (9 regular 6h, 0 <1h) | 0 | 0.00% | 0.00% | 100.00% | 0 | **Insufficient data** | fewer than 24 obs (n=10); short span (2.2d < 30d) | Unsuitable (insufficient observations/span) | Unsuitable (insufficient observations) |
| `TSGWD_1199` | KAMAREDDY | 19 | 2020-12-28 to 2020-12-31 | 6h median (13 regular 6h, 4 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Insufficient data** | fewer than 24 obs (n=19); short span (3.4d < 30d); negative values only (unverified datum/sign convention); 4 sub-hourly commissioning pts | Unsuitable (insufficient observations/span) | Unsuitable (insufficient observations) |
| `TSGWD_1276` | MAHABUBABAD | 410 | 2020-09-21 to 2020-12-31 | 6h median (405 regular 6h, 3 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 3 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_1315` | NARAYANPET | 321 | 2020-10-13 to 2020-12-31 | 6h median (317 regular 6h, 2 <1h) | 0 | 0.00% | 0.00% | 100.00% | 0 | **Suitable with caution** | 2 sub-hourly commissioning pts | Partial (~3 months late-2020 only; insufficient for multi-year seasonal cycle) | Exploratory level-excursion checks only (no pump telemetry; datum unconfirmed) |
| `TSGWD_1380` | MEDCHAL | 306 | 2020-09-07 to 2020-12-31 | 6h median (289 regular 6h, 14 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 1 gap(s) >24h (max 1033.5h); 14 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_1429` | NAGARKURNOOL | 347 | 2020-10-09 to 2020-12-31 | 6h median (331 regular 6h, 10 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 10 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_1457` | NALGONDA | 1 | 1999-11-30 to 1999-11-30 | single_reading | 0 | 100.00% | 0.00% | 0.00% | 0 | **Insufficient data** | fewer than 24 obs (n=1); short span (0.0d < 30d); 100% zero readings | Unsuitable (insufficient observations/span) | Unsuitable (insufficient observations) |
| `TSGWD_1483` | NALGONDA | 149 | 2020-11-25 to 2020-12-31 | 6h median (144 regular 6h, 3 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 3 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_1667` | SIDDIPET | 1 | 2005-09-05 to 2005-09-05 | single_reading | 0 | 0.00% | 0.00% | 100.00% | 0 | **Insufficient data** | fewer than 24 obs (n=1); short span (0.0d < 30d) | Unsuitable (insufficient observations/span) | Unsuitable (insufficient observations) |
| `TSGWD_1778` | SURYAPET | 406 | 2020-09-22 to 2020-12-31 | 6h median (399 regular 6h, 3 <1h) | 0 | 0.00% | 0.00% | 100.00% | 0 | **Suitable with caution** | 3 sub-hourly commissioning pts | Partial (~3 months late-2020 only; insufficient for multi-year seasonal cycle) | Exploratory level-excursion checks only (no pump telemetry; datum unconfirmed) |
| `TSGWD_3080` | KHAMMAM | 428 | 2020-09-16 to 2020-12-31 | 6h median (424 regular 6h, 2 <1h) | 0 | 0.00% | 0.00% | 100.00% | 0 | **Suitable with caution** | 2 sub-hourly commissioning pts | Partial (~3 months late-2020 only; insufficient for multi-year seasonal cycle) | Exploratory level-excursion checks only (no pump telemetry; datum unconfirmed) |
| `TSGWD_3142` | NALGONDA | 433 | 2020-09-15 to 2020-12-31 | 6h median (428 regular 6h, 3 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 3 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |
| `TSGWD_4005` | KHAMMAM | 429 | 2020-09-16 to 2020-12-31 | 6h median (425 regular 6h, 2 <1h) | 0 | 0.00% | 100.00% | 0.00% | 0 | **Measurement convention unverified** | negative values only (unverified datum/sign convention); 2 sub-hourly commissioning pts | Blocked until datum/sign convention confirmed with Telangana GWD | Blocked until datum/sign convention confirmed with Telangana GWD |

## 4. Manual Dataset Summary & Notable Flagged Stations (`1,024` Stations)

- **Suitable for analysis:** `133` stations (`0%` zeros, `0` negative values, `136–153` monthly observations across `2007–2020`).
- **Suitable with caution:** `882` stations (partial exact-`0.0` entries, `>10 m` zero/non-zero jumps, or missing coordinates on `6` stations).
- **Measurement convention unverified:** `9` stations (`6` all-zero stations + `3` stations with negative values).

### Six All-Zero Manual Stations (`100%` Exact `0.0 m`)
| Station ID | District | Obs | Date Range |
|---|---|---:|---|
| `TSGWD_1338` | MANCHERIAL | 140 | 2007-05-01 to 2020-01-22 |
| `TSGWD_1403` | MEDCHAL | 136 | 2007-05-01 to 2019-09-01 |
| `TSGWD_1409` | NAGARKURNOOL | 136 | 2007-05-01 to 2019-09-01 |
| `TSGWD_1444` | NALGONDA | 136 | 2007-05-01 to 2019-09-01 |
| `TSGWD_3053` | HYDERABAD | 136 | 2007-05-01 to 2019-09-01 |
| `TSGWD_3138` | VIKARABAD | 136 | 2007-05-01 to 2019-09-01 |

### Three Mixed-Sign Manual Stations (Negative Readings Present)
| Station ID | District | Obs | Neg Count | Min (m) | Max (m) | Zero % |
|---|---|---:|---:|---:|---:|---:|
| `TSGWD_1257` | KUMURAM BHEEM | 148 | 3 | -0.73 | 2.85 | 80.41% |
| `TSGWD_1631` | SANGA REDDY | 153 | 1 | -0.13 | 12.64 | 63.40% |
| `TSGWD_1714` | SIDDIPET | 153 | 1 | -0.03 | 12.03 | 0.65% |

## 5. Key Findings Across Investigations (Tasks 1–4)

- **Zero Readings (`manual`):** `72,273` / `153,621` (`47.05%`). Concentrated heavily in `2007–2014` (`63.4%–67.7%` per year), dropping to `0.0%` in `2017` and `0.22%` in `2020`, while flat across calendar months (`44.3%–49.3%`). `568` stations have consecutive zero/non-zero jumps `> 10 m` (`1,918` total transitions `> 10 m`).
- **Sign Conventions (`telemetry`):** `RL_MSL` is 100% null; measurement datum/sign is unverified. `TSGWD_1155` stays between `+28.8` and `+29.3 m` through `2020-12-28T12:38:00`, drops `-34.751 m` in 20 minutes to `-5.551 m` (`12:58:00`), and ranges down to `-13.312 m` through `2020-12-31`.
- **Matching Station IDs (`16` shared):** Exact `0.0 km` coordinates and matching districts/tehsils, but **0 overlapping calendar months** (`manual` ends `2020-01-22`, main `telemetry` begins `2020-09-07` except older 1999–2006 fragments) and divergent numeric ranges (`TSGWD_1315/1778/3080` sit at `30.3–31.4 m` in telemetry vs. `1.78–20.45 m` non-zero manual). Records must **not** be merged.
- **Telemetry Sampling:** `3,746` regular 6-hourly readings, `76` sub-hourly (`<1h`, including 1-minute commissioning bursts), `22` `1h–5.75h`, `1` `6.25h–24h`, `4` large gaps (`>24h`, up to `54,756h`). `5` stations have `< 24` observations.