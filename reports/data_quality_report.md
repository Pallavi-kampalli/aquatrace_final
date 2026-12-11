# AQUATRACE Synthetic Data Quality & Validation Report

> **Provenance Notice:** All datasets audited in this report are 100% **SYNTHETIC**.

**Overall Validation Status:** ALL CHECKS PASSED

## 1. Automated Validation Checks

| Check | Status | Details |
|---|---|---|
| `pk_wells` | PASS | 50 unique well_ids |
| `pk_well_monitoring` | PASS | 1,914,128 rows checked |
| `pk_well_fingerprint` | PASS | 18,250 rows checked |
| `pk_seasonal_groundwater` | PASS | 18,250 rows checked |
| `pk_events` | PASS | 1600 unique event_id and scenario_id |
| `referential_integrity_wells_regions` | PASS | All well_id and region_id foreign keys match wells.csv |
| `timestamps_iso_chronological` | PASS | Span: 2025-01-01T00:00:00+05:30 to 2025-12-31T23:45:00+05:30 |
| `data_source_synthetic` | PASS | All 5 datasets tagged SYNTHETIC |
| `physical_bounds_water_level_and_rain` | PASS | Valid water_level_depth_m in [8.95, 51.49] m, strictly above well bottom |
| `pump_current_status_consistency` | PASS | Violations outside documented faults/mismatches: OFF_high_curr=0, ON_low_curr=0 |
| `explicit_missing_reading_alignment` | PASS | Missing readings count: 3,281 (0.17%) |
| `flow_meter_actual_volume_rules` | PASS | Populated actual_volume_litres=1055/1600 events; 100% on flow-meter wells and distinct from authorized |
| `timeseries_drawdown_recovery_agreement` | PASS | Checked 127 COMPLETE events: max drawdown discrepancy=0.0010 m, 90% recovery threshold verified |
| `scenario_label_ground_truth_alignment` | PASS | Mismatch telemetry rows=2642; regional decline events in elevated regional trend=84.4% |
| `seasonal_peer_consistency` | PASS | Mean peer wells per observation=9.00; regional_decline_indicator counts={'NORMAL': 9410, 'REGIONAL_DECLINE': 7170, 'WATCH_REGIONAL_DECLINE': 1670} |
| `ml_leakage_guards` | PASS | Passed 7 anti-leakage checks across splits & features |

## 2. Dataset Row Counts & Coverage

| Dataset | Row Count |
|---|---:|
| `wells.csv` | 50 |
| `well_monitoring.csv` | 1,914,128 |
| `well_fingerprint.csv` | 18,250 |
| `seasonal_groundwater.csv` | 18,250 |
| `extraction_recovery_events.csv` | 1,600 |

- **Well coverage:** 50 independent synthetic borewells across 5 Telangana regions.
- **Time coverage:** `2025-01-01T00:00:00+05:30` to `2025-12-31T23:45:00+05:30` (365 days/well).

## 3. Missing-Value Audit (Non-Zero Missingness & Key Columns)

| Dataset | Column | Missing Count | Missing % |
|---|---|---:|---:|
| `well_monitoring.csv` | `water_level_depth_m` | 3,281 | 0.171% |
| `well_fingerprint.csv` | `drawdown_m` | 3,048 | 16.701% |
| `well_fingerprint.csv` | `maximum_drawdown_m` | 3,048 | 16.701% |
| `well_fingerprint.csv` | `drawdown_rate_m_per_hour` | 3,048 | 16.701% |
| `well_fingerprint.csv` | `recovery_rate_m_per_hour` | 3,058 | 16.756% |
| `well_fingerprint.csv` | `recovery_time_min` | 3,248 | 17.797% |
| `well_fingerprint.csv` | `average_pump_current_a` | 3,016 | 16.526% |
| `extraction_recovery_events.csv` | `actual_volume_litres` | 545 | 34.062% |
| `extraction_recovery_events.csv` | `pre_pumping_resting_level_m` | 64 | 4.000% |
| `extraction_recovery_events.csv` | `maximum_drawdown_m` | 64 | 4.000% |
| `extraction_recovery_events.csv` | `drawdown_rate_m_per_hour` | 64 | 4.000% |
| `extraction_recovery_events.csv` | `recovery_rate_m_per_hour` | 87 | 5.438% |
| `extraction_recovery_events.csv` | `recovery_time_min` | 208 | 13.000% |