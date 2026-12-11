# AQUATRACE — Real Telangana Feature Engineering & Model Integration Assessment

## Part 1: Future Feature Engineering Readiness (`src/real_telangana/feature_prep.py`)

### Reliably Derivable Features (Groundwater-Level Only)
Implemented non-destructively in `prepare_telangana_groundwater_features()` reusing AQUATRACE's `get_seasonal_period()`, `safe_theil_sen_slope()`, and `mann_kendall_test()`:
1. `level_change`: Per-station consecutive difference $h_t - h_{t-1}$ (preserving each station's sign convention).
2. `level_change_rate`: `level_change` divided by actual elapsed days $\Delta t_{\text{days}}$ (critical because manual intervals vary around 28–31 days with gaps, and telemetry includes 1-min bursts and multi-hour gaps).
3. `rolling_level_mean`: Causal per-station rolling mean over recent observations (no future lookahead).
4. `rolling_level_std`: Causal per-station rolling standard deviation (captures short-term variability).
5. `monthly_groundwater_mean`: Per-station, per-calendar-month mean groundwater level.
6. `seasonal_groundwater_change`: Shift in station mean across consecutive Telangana IMD seasons (`WINTER`, `PRE_MONSOON`, `SOUTHWEST_MONSOON`, `POST_MONSOON`).
7. `yearly_groundwater_trend`: Station-level Theil-Sen slope (`m/year`) and Mann-Kendall $Z$/$p$ statistics (only computed where valid observations `>= 12`).

### Explicitly Prohibited Features (Must NOT Be Generated from Public GWD Data)
- **Pumping Drawdown (`drawdown_m`, `maximum_drawdown_m`, `drawdown_rate_m_per_hour`):** Must NOT be computed as pumping-event features because pump ON/OFF timestamps are absent, measurement sign conventions differ across stations, and monthly/6-hourly piezometer levels conflate regional seasonal head shifts with local pumping.
- **IoT Pump/Meter Fields:** `pump_current`, `pump_voltage`, `pump_runtime`, `registered_flow`, and `registered_volume` do not exist in public Telangana GWD datasets and must NEVER be fabricated or inferred from water levels.

---

## Part 2: Integration Assessment for Models A, B, C, and D (No Retraining Performed)

| Model | Current Schema / Inputs | Compatibility with Real Telangana Data | Assessment & Recommended Path |
|---|---|---|---|
| **Model A** (`anomaly_model.pkl`, Isolation Forest + Median/MAD) | 10 daily pumping-fingerprint features (`drawdown_m`, `maximum_drawdown_m`, `drawdown_rate_m_per_hour`, `recovery_rate_m_per_hour`, `pump_duration_min`, `pumping_sessions_per_day`, `average_pump_current_a`, `resting_water_level_m`, variabilities). | **Incompatible as-is** (8 of 10 features require pump telemetry). | **Level-Only Validation Track:** On the 11 telemetry stations with `>= 24` readings (after resolving mixed sign conventions like `TSGWD_1155`), Median/MAD or Isolation Forest can be evaluated on *groundwater-level-only* features (`water_level_m`, `level_change_rate`, `rolling_level_std`) to detect statistical level excursions—never labelled as illegal extraction. |
| **Model B** (`event_classifier.pkl`, HistGradientBoostingClassifier) | 23 event-level features + 8 synthetic extraction scenario classes (`NORMAL_AUTHORIZED`, `EXCESS_AUTHORIZED`, `SUSPICIOUS_UNVERIFIED`, etc.). | **Not Compatible / Do Not Train.** | **Do NOT train or evaluate Model B** on these datasets: they lack pump current, pump status, authorized quotas, flow-meter volumes, and verified pumping-event labels. |
| **Model C** (`recovery_model.pkl`, Quantile GBR) | 17 shutdown-time features predicting 90% post-shutdown recovery (`recovery_time_min`). | **Not Compatible / Do Not Train.** | **Do NOT use** sparse monthly/manual observations or unlabelled 6-hourly piezometer data to train or validate short-term pump-off recovery; pump stop times and pre-pumping resting baselines are unknown. |
| **Model D** (`seasonal_model.pkl`, Theil-Sen + Mann-Kendall + LOO Peers) | `SeasonalRegionalAnalyzer` using trailing well level, leave-one-out regional peers, and rolling rainfall (`>= 10` obs, `>= 4` peers). | **Highly Compatible (Primary Target).** | **Directly applicable to `telangana_manual_clean.csv`** (`1,024` stations across `33` districts, `136–153` monthly readings over `2007–2020`). District-level leave-one-out peer comparison, Theil-Sen slopes, and Mann-Kendall tests can validate regional seasonal decline vs. localized station shifts once exact-`0.0` manual entries are audited/flagged and district rainfall is linked. |