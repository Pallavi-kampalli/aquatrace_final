# AQUATRACE Synthetic Dataset Summary

> **Disclaimer:** All records are fully **SYNTHETIC** (`data_source = SYNTHETIC`) and generated from an independent-borewell hydrogeological simulation (seed=42). They do not represent real-world measured groundwater data.

## 1. Borewell Population Overview

- **Total Synthetic Borewells:** 50
- **Regions (10 wells each):** TG_REG_CENTRAL, TG_REG_EAST, TG_REG_NORTH, TG_REG_SOUTH, TG_REG_WEST
- **Well Depth Range:** 41.9 m to 97.5 m
- **Baseline Resting Depth Range:** 10.89 m to 35.17 m
- **Flow Meter Availability:** 39/50 wells simulated with inline flow meters

### Aquifer Distribution

| Aquifer Type (Synthetic) | Count |
|---|---:|
| `FRACTURED_GRANITE_SYNTH` | 15 |
| `WEATHERED_BASALT_SYNTH` | 13 |
| `ALLUVIAL_SAND_SYNTH` | 8 |
| `GNEISSIC_HARDROCK_SYNTH` | 8 |
| `SEDIMENTARY_SHALE_SYNTH` | 6 |

## 2. Event Scenario Distribution (Illustrative Synthetic Prevalence)

| Event Label | Count | Share (%) |
|---|---:|---:|
| `NORMAL_AUTHORIZED` | 640 | 40.00% |
| `EXCESS_AUTHORIZED` | 192 | 12.00% |
| `SUSPICIOUS_UNVERIFIED` | 192 | 12.00% |
| `REGIONAL_SEASONAL_DECLINE` | 192 | 12.00% |
| `RAPID_DRAWDOWN` | 128 | 8.00% |
| `SLOW_RECOVERY` | 128 | 8.00% |
| `SENSOR_FAULT` | 64 | 4.00% |
| `PUMP_STATUS_MISMATCH` | 64 | 4.00% |

## 3. Event Quality Distribution

| Event Quality | Count |
|---|---:|
| `COMPLETE` | 1392 |
| `PARTIAL_RECOVERY_CENSORED` | 121 |
| `DEGRADED_SENSOR` | 64 |
| `NO_DRAWDOWN_DETECTED` | 23 |