"""Unit and integration tests for all 4 AQUATRACE models, schemas, constraints, and leakage guards."""

from __future__ import annotations

import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import EVENTS_DIR, METADATA_DIR, MODELS_DIR, PROCESSED_DIR
from src.evaluation.leakage_checks import (
    assert_no_forbidden_features,
    get_leave_region_out_holdout,
    get_leave_wells_out_holdout,
    make_chronological_masks,
    run_all_leakage_checks,
)
from src.training.train_anomaly import (
    ANOMALY_FEATURES,
    MIN_BASELINE_DAYS,
    WellAnomalyDetector,
    train_anomaly_model,
)
from src.training.train_event_classifier import EVENT_ALL_FEATURES
from src.training.train_recovery import RECOVERY_ALL_FEATURES, fit_recovery_bundle, build_recovery_dataframe
from src.training.train_seasonal import GB_COMPARE_CAT_FEATURES, GB_COMPARE_NUM_FEATURES, train_seasonal_model


def test_model_training_routines_without_overwriting() -> None:
    """Verify training entrypoints run end-to-end and return valid summary dicts."""
    res_a = train_anomaly_model(save_artifacts=False)
    assert res_a["calibrated_wells"] == 50
    assert res_a["train_normal_rows"] > 1000

    comp_df, _ = build_recovery_dataframe()
    tr_m, _, _ = make_chronological_masks(comp_df["date"])
    bundle_c = fit_recovery_bundle(comp_df.loc[tr_m].head(250), use_log1p=True)
    preds_c = bundle_c.predict(comp_df.loc[~tr_m].head(20))
    assert len(preds_c) == 20 and (preds_c["lower_recovery_time_min"] >= 0).all()

    res_d = train_seasonal_model(save_artifacts=False)
    assert res_d["train_rows"] > 10000


def test_saved_artifacts_load_in_fresh_python_process() -> None:
    """Verify all saved model artifacts load cleanly in a fresh Python subprocess with metadata."""
    script = (
        "import json, joblib; "
        "a = joblib.load('models/anomaly_model.pkl'); "
        "b = joblib.load('models/event_classifier.pkl'); "
        "c = joblib.load('models/recovery_model.pkl'); "
        "d = joblib.load('models/seasonal_model.pkl'); "
        "assert hasattr(a, 'version') and hasattr(a, 'features') and hasattr(a, 'target_definition') and hasattr(a, 'preprocessing_requirements'); "
        "assert hasattr(b, 'version') and hasattr(b, 'features') and hasattr(b, 'target_definition') and hasattr(b, 'preprocessing_requirements'); "
        "assert hasattr(c, 'version') and hasattr(c, 'features') and hasattr(c, 'target_definition') and hasattr(c, 'preprocessing_requirements'); "
        "assert d['version'] and d['features'] and d['target_definition'] and d['preprocessing_requirements']; "
        "wb = json.loads(open('models/well_baselines.json').read()); "
        "sc = json.loads(open('models/seasonal_config.json').read()); "
        "assert len(wb['wells']) == 50 and 'outputs' in sc; "
        "print('FRESH_LOAD_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "FRESH_LOAD_OK" in proc.stdout


def test_anomaly_unknown_well_insufficient_baseline_and_calibration() -> None:
    """Model A must return INSUFFICIENT_BASELINE for unknown/under-calibrated wells and support calibration."""
    det: WellAnomalyDetector = joblib.load(MODELS_DIR / "anomaly_model.pkl")

    # 1. Unknown well -> INSUFFICIENT_BASELINE
    unknown_row = pd.DataFrame(
        [
            {
                "well_id": "UNKNOWN-999",
                "resting_water_level_m": 25.0,
                "resting_level_variability_m": 0.05,
                "drawdown_m": 5.0,
                "maximum_drawdown_m": 5.2,
                "drawdown_rate_m_per_hour": 3.0,
                "recovery_rate_m_per_hour": 2.2,
                "pump_duration_min": 95.0,
                "pumping_sessions_per_day": 2,
                "average_pump_current_a": 10.5,
                "water_level_variability_m": 1.2,
            }
        ]
    )
    out_unk = det.predict(unknown_row)
    assert out_unk["status"].iloc[0] == "INSUFFICIENT_BASELINE"
    assert np.isnan(out_unk["anomaly_score"].iloc[0])

    # 2. Insufficient calibration (< MIN_BASELINE_DAYS) stays INSUFFICIENT_BASELINE
    short_calib = pd.concat([unknown_row.assign(well_id="SHORT-WELL")] * (MIN_BASELINE_DAYS - 1), ignore_index=True)
    res_short = det.calibrate_well("SHORT-WELL", short_calib)
    assert res_short["sufficient"] is False
    assert det.predict(short_calib.iloc[[0]])["status"].iloc[0] == "INSUFFICIENT_BASELINE"

    # 3. Sufficient calibration (>= MIN_BASELINE_DAYS) -> predicts NORMAL on matching obs, ANOMALOUS on extreme
    rng = np.random.default_rng(7)
    calib_df = pd.DataFrame(
        {
            "well_id": ["NEW-WELL-1"] * 25,
            "resting_water_level_m": 22.0 + rng.normal(0, 0.2, 25),
            "resting_level_variability_m": 0.04 + rng.uniform(0, 0.02, 25),
            "drawdown_m": 4.5 + rng.normal(0, 0.2, 25),
            "maximum_drawdown_m": 4.7 + rng.normal(0, 0.2, 25),
            "drawdown_rate_m_per_hour": 2.8 + rng.normal(0, 0.15, 25),
            "recovery_rate_m_per_hour": 2.4 + rng.normal(0, 0.15, 25),
            "pump_duration_min": 90.0 + rng.normal(0, 5.0, 25),
            "pumping_sessions_per_day": [2] * 25,
            "average_pump_current_a": 10.0 + rng.normal(0, 0.2, 25),
            "water_level_variability_m": 1.1 + rng.normal(0, 0.08, 25),
        }
    )
    res_ok = det.calibrate_well("NEW-WELL-1", calib_df)
    assert res_ok["sufficient"] is True

    normal_query = calib_df.iloc[[0]].copy()
    extreme_query = calib_df.iloc[[0]].copy()
    extreme_query["drawdown_m"] = 18.0
    extreme_query["maximum_drawdown_m"] = 20.0
    extreme_query["drawdown_rate_m_per_hour"] = 14.0
    extreme_query["pump_duration_min"] = 280.0

    pred_norm = det.predict(normal_query)
    pred_ext = det.predict(extreme_query)
    assert pred_norm["status"].iloc[0] == "NORMAL"
    assert pred_ext["status"].iloc[0] == "ANOMALOUS"
    assert pred_ext["anomaly_score"].iloc[0] > pred_norm["anomaly_score"].iloc[0]

    # 4. Query row with too many missing features -> INSUFFICIENT_BASELINE
    sparse_query = normal_query.copy()
    for c in ANOMALY_FEATURES[:-1]:
        sparse_query[c] = np.nan
    assert det.predict(sparse_query)["status"].iloc[0] == "INSUFFICIENT_BASELINE"


def test_event_classifier_schema_missing_features_and_abstention() -> None:
    """Model B handles missing features and returns INSUFFICIENT_EVIDENCE when uncertain/empty."""
    bundle = joblib.load(MODELS_DIR / "event_classifier.pkl")

    # Row with all missing features must abstain to INSUFFICIENT_EVIDENCE cleanly
    empty_row = pd.DataFrame([{c: np.nan for c in EVENT_ALL_FEATURES}])
    out_empty = bundle.predict(empty_row)
    assert set(["predicted_label", "raw_predicted_label", "confidence", "abstained"]).issubset(out_empty.columns)
    assert out_empty["predicted_label"].iloc[0] == "INSUFFICIENT_EVIDENCE"
    assert bool(out_empty["abstained"].iloc[0]) is True

    # Row with partial missingness (e.g., missing actual_volume_litres) succeeds
    partial_row = pd.DataFrame(
        [
            {
                "pump_duration_min": 85.0,
                "authorized_volume_litres": 15000.0,
                "actual_volume_litres": np.nan,
                "has_actual_volume": 0,
                "volume_over_authorized_ratio": np.nan,
                "pre_pumping_resting_level_m": 24.5,
                "maximum_drawdown_m": 5.1,
                "drawdown_rate_m_per_hour": 3.6,
                "event_start_hour": 7,
                "rel_resting_offset_m": 0.2,
                "rel_drawdown_ratio": 1.0,
                "rel_duration_ratio": 1.0,
                "event_mean_pump_current_a": 10.4,
                "event_pump_on_fraction": 1.0,
                "event_sensor_ok_fraction": 1.0,
                "current_vs_nominal_ratio": 1.0,
                "regional_groundwater_trend_m": 0.1,
                "local_minus_peer_depth_m": -0.3,
                "rolling_7_day_rainfall_mm": 12.0,
                "cumulative_30_day_rainfall_mm": 65.0,
                "aquifer_type": "FRACTURED_GRANITE_SYNTH",
                "seasonal_period": "SOUTHWEST_MONSOON",
                "regional_decline_indicator": "NORMAL",
            }
        ]
    )
    out_part = bundle.predict(partial_row)
    assert 0.0 <= float(out_part["confidence"].iloc[0]) <= 1.0
    assert out_part["raw_predicted_label"].iloc[0] in bundle.labels


def test_recovery_prediction_schema_constraints_and_missing_handling() -> None:
    """Model C enforces nonnegative ordered quantile predictions and handles missing features."""
    rec_bundle = joblib.load(MODELS_DIR / "recovery_model.pkl")

    sample = pd.DataFrame(
        [
            {
                "pump_duration_min": 95.0,
                "pre_pumping_resting_level_m": 24.0,
                "maximum_drawdown_m": 6.2,
                "drawdown_rate_m_per_hour": 3.9,
                "event_start_hour": 8,
                "baseline_resting_water_depth_m": 23.0,
                "well_depth_m": 75.0,
                "typical_recovery_rate_m_per_hour": 2.4,
                "local_resting_offset_m": 1.0,
                "depth_at_stop_est_m": 30.2,
                "physics_time_estimate_min": 155.0,
                "rolling_7_day_rainfall_mm": 0.0,
                "cumulative_30_day_rainfall_mm": 5.0,
                "regional_groundwater_trend_m": 0.8,
                "nearby_well_average_depth_m": 25.0,
                "aquifer_type": "FRACTURED_GRANITE_SYNTH",
                "seasonal_period": "PRE_MONSOON",
            },
            {c: np.nan for c in RECOVERY_ALL_FEATURES},
        ]
    )
    preds = rec_bundle.predict(sample)
    assert list(preds.columns) == ["predicted_recovery_time_min", "lower_recovery_time_min", "upper_recovery_time_min"]
    assert (preds["lower_recovery_time_min"] >= 0.0).all()
    assert (preds["lower_recovery_time_min"] <= preds["predicted_recovery_time_min"]).all()
    assert (preds["predicted_recovery_time_min"] <= preds["upper_recovery_time_min"]).all()


def test_seasonal_data_sufficiency_and_outputs() -> None:
    """Model D enforces sufficiency rules (INSUFFICIENT_EVIDENCE) and distinguishes regional vs local."""
    s_bundle = joblib.load(MODELS_DIR / "seasonal_model.pkl")
    analyzer = s_bundle["analyzer"]

    test_rows = pd.DataFrame(
        [
            # Insufficient window observations
            {
                "window_valid_obs": 4,
                "nearby_well_count": 9,
                "local_anomaly_m": 0.2,
                "peer_anomaly_m": 0.1,
                "local_vs_peer_excess_m": 0.1,
                "well_theil_sen_slope": 0.01,
                "well_mk_p_value": 0.4,
                "peer_theil_sen_slope": 0.01,
                "peer_mk_p_value": 0.4,
                "regional_groundwater_trend_m": 0.1,
                "cumulative_30_day_rainfall_mm": 20.0,
            },
            # Insufficient peer wells
            {
                "window_valid_obs": 21,
                "nearby_well_count": 2,
                "local_anomaly_m": 2.0,
                "peer_anomaly_m": 0.1,
                "local_vs_peer_excess_m": 1.9,
                "well_theil_sen_slope": 0.08,
                "well_mk_p_value": 0.01,
                "peer_theil_sen_slope": 0.0,
                "peer_mk_p_value": 0.9,
                "regional_groundwater_trend_m": 0.1,
                "cumulative_30_day_rainfall_mm": 20.0,
            },
            # Regional decline (both local and peers declined together)
            {
                "window_valid_obs": 21,
                "nearby_well_count": 9,
                "local_anomaly_m": 2.1,
                "peer_anomaly_m": 2.0,
                "local_vs_peer_excess_m": 0.1,
                "well_theil_sen_slope": 0.06,
                "well_mk_p_value": 0.005,
                "peer_theil_sen_slope": 0.06,
                "peer_mk_p_value": 0.005,
                "regional_groundwater_trend_m": 1.9,
                "cumulative_30_day_rainfall_mm": 12.0,
            },
            # Localized anomaly (local deeper, peers calm)
            {
                "window_valid_obs": 21,
                "nearby_well_count": 9,
                "local_anomaly_m": 2.0,
                "peer_anomaly_m": 0.1,
                "local_vs_peer_excess_m": 1.9,
                "well_theil_sen_slope": 0.08,
                "well_mk_p_value": 0.002,
                "peer_theil_sen_slope": 0.0,
                "peer_mk_p_value": 0.85,
                "regional_groundwater_trend_m": 0.1,
                "cumulative_30_day_rainfall_mm": 60.0,
            },
            # Normal stable
            {
                "window_valid_obs": 21,
                "nearby_well_count": 9,
                "local_anomaly_m": 0.15,
                "peer_anomaly_m": 0.1,
                "local_vs_peer_excess_m": 0.05,
                "well_theil_sen_slope": 0.0,
                "well_mk_p_value": 0.7,
                "peer_theil_sen_slope": 0.0,
                "peer_mk_p_value": 0.7,
                "regional_groundwater_trend_m": 0.1,
                "cumulative_30_day_rainfall_mm": 120.0,
            },
        ]
    )
    out = analyzer.predict(test_rows)
    assert out["status"].tolist() == [
        "INSUFFICIENT_EVIDENCE",
        "INSUFFICIENT_EVIDENCE",
        "POSSIBLE_REGIONAL_DECLINE",
        "LOCALIZED_ANOMALY",
        "NO_SIGNIFICANT_REGIONAL_DECLINE",
    ]


def test_target_and_post_recovery_leakage_prevention() -> None:
    """Verify leakage guards block forbidden fields, post-recovery fields, and split overlaps."""
    for bad_col in [
        "event_id",
        "scenario_id",
        "event_label",
        "extraction_authorization_status",
        "data_source",
        "recovery_rate_m_per_hour",
        "recovery_time_min",
        "event_quality",
    ]:
        with pytest.raises(ValueError, match="LEAKAGE GUARD"):
            assert_no_forbidden_features(
                EVENT_ALL_FEATURES + [bad_col],
                task_name="test_event",
                forbid_post_event_recovery=True,
            )

    events_df = pd.read_csv(EVENTS_DIR / "extraction_recovery_events.csv")
    fp_df = pd.read_csv(PROCESSED_DIR / "well_fingerprint.csv")
    wells_df = pd.read_csv(METADATA_DIR / "wells.csv")

    res = run_all_leakage_checks(
        events_df=events_df,
        fingerprint_df=fp_df,
        wells_df=wells_df,
        model_feature_registry={
            "anomaly_model": ANOMALY_FEATURES,
            "event_classifier": EVENT_ALL_FEATURES,
            "recovery_model": RECOVERY_ALL_FEATURES,
            "seasonal_model": GB_COMPARE_NUM_FEATURES + GB_COMPARE_CAT_FEATURES,
        },
    )
    assert res["all_passed"] is True

    # Confirm LWO and LRO well sets are disjoint
    tr_w, ho_w = get_leave_wells_out_holdout(wells_df)
    assert len(tr_w) == 40 and len(ho_w) == 10 and set(tr_w).isdisjoint(set(ho_w))
    tr_r, ho_r = get_leave_region_out_holdout(wells_df, "TG_REG_WEST")
    assert len(tr_r) == 40 and len(ho_r) == 10 and set(tr_r).isdisjoint(set(ho_r))
