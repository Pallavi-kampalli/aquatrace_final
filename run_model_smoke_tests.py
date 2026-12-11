"""Software execution smoke tests for all four saved AQUATRACE models.

NOTE: This script verifies model loading, feature availability, inference
execution, output schemas, and numerical/domain invariants across the full
assembled feature frames. It is a software smoke test ONLY and does NOT compute
accuracy/error metrics on training data or replace held-out evaluation
(see reports/model_evaluation.md for chronological, Leave-Wells-Out, and
Leave-Region-Out evaluations).
"""

from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd

from src.training.train_anomaly import prepare_anomaly_dataframe
from src.training.train_event_classifier import build_event_feature_frame
from src.training.train_recovery import build_recovery_dataframe
from src.training.train_seasonal import SEASONAL_OUTPUT_CLASSES, build_seasonal_analysis_frame

SEASONAL_ANALYZER_INPUT_COLS = [
    "window_valid_obs",
    "nearby_well_count",
    "local_anomaly_m",
    "peer_anomaly_m",
    "local_vs_peer_excess_m",
    "well_theil_sen_slope",
    "well_mk_p_value",
    "peer_theil_sen_slope",
    "peer_mk_p_value",
    "regional_groundwater_trend_m",
    "cumulative_30_day_rainfall_mm",
]


def section(name: str) -> None:
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)


def check_predictions(name: str, predictions: pd.DataFrame, expected_rows: int) -> None:
    print(f"\n{name} prediction output:")
    print("Rows:", len(predictions), f"(expected {expected_rows})")
    assert len(predictions) == expected_rows, (
        f"{name} row count mismatch: got {len(predictions)}, expected {expected_rows}"
    )
    print("Columns:", list(predictions.columns))
    print("\nMissing values:")
    print(predictions.isna().sum().to_string())

    for col in ["status", "predicted_label", "abstained"]:
        if col in predictions.columns:
            print(f"\n{col} distribution:")
            print(predictions[col].value_counts(dropna=False).to_string())


def check_feature_availability(name: str, required_cols: list[str], df: pd.DataFrame) -> None:
    print(f"\n{name.upper()} ({len(required_cols)} required input columns)")
    missing_cols = [col for col in required_cols if col not in df.columns]
    for col in required_cols:
        if col not in df.columns:
            print("MISSING COLUMN:", col)
        else:
            print(f"{col}: {df[col].notna().sum()} non-missing / {len(df)}")
    assert not missing_cols, f"{name} is missing required columns: {missing_cols}"


def run_test(name: str, function, results: dict[str, bool]) -> None:
    try:
        function()
        print(f"\n[{name}] PASSED")
        results[name] = True
    except Exception as e:
        print(f"\n[{name}] FAILED")
        print(type(e).__name__ + ":", e)
        results[name] = False


def main() -> int:
    os.makedirs("reports/smoke_test", exist_ok=True)
    results: dict[str, bool] = {}

    section("0. SMOKE TEST SCOPE NOTICE")
    print(
        "Running software execution & output-invariant smoke tests ONLY.\n"
        "Training-data accuracy is intentionally NOT computed here; refer to\n"
        "reports/model_evaluation.md for proper held-out evaluation metrics."
    )

    section("1. MODEL A — WELL ANOMALY DETECTION")

    def test_anomaly() -> None:
        model = joblib.load("models/anomaly_model.pkl")
        print("anomaly loaded:", type(model).__name__)

        anomaly_df = prepare_anomaly_dataframe()
        print(f"anomaly dataset: {anomaly_df.shape[0]} rows, {anomaly_df.shape[1]} columns")

        required_cols = ["well_id"] + list(model.features)
        check_feature_availability("anomaly", required_cols, anomaly_df)

        model_input = anomaly_df[required_cols]
        predictions = model.predict(model_input)

        expected_cols = [
            "well_id",
            "status",
            "anomaly_score",
            "mad_score",
            "mad_status",
            "threshold",
            "mad_threshold",
        ]
        assert list(predictions.columns) == expected_cols, f"Unexpected columns: {list(predictions.columns)}"
        check_predictions("ANOMALY", predictions, expected_rows=len(model_input))

        valid_statuses = {"NORMAL", "ANOMALOUS", "INSUFFICIENT_BASELINE"}
        observed_statuses = set(predictions["status"].dropna().unique())
        assert observed_statuses.issubset(valid_statuses), f"Invalid status values: {observed_statuses}"
        assert predictions["status"].notna().all(), "Null status values found in anomaly predictions"

        scored_mask = predictions["status"] != "INSUFFICIENT_BASELINE"
        assert np.isfinite(predictions.loc[scored_mask, "anomaly_score"]).all(), "Non-finite anomaly_score on scored rows"
        assert np.isfinite(predictions.loc[scored_mask, "mad_score"]).all(), "Non-finite mad_score on scored rows"

        predictions.to_csv("reports/smoke_test/anomaly_predictions.csv", index=False)

        print("\nSimulated day_label distribution (informational only):")
        print(anomaly_df["day_label"].value_counts().to_string())

    run_test("ANOMALY", test_anomaly, results)

    section("2. MODEL B — EXTRACTION EVENT CLASSIFICATION")

    def test_event() -> None:
        model = joblib.load("models/event_classifier.pkl")
        print("event loaded:", type(model).__name__)

        event_df = build_event_feature_frame()
        print(f"event dataset: {event_df.shape[0]} rows, {event_df.shape[1]} columns")

        required_cols = list(model.features)
        check_feature_availability("event", required_cols, event_df)

        model_input = event_df[required_cols]
        predictions = model.predict(model_input)

        for col in ["predicted_label", "raw_predicted_label", "confidence", "abstained"]:
            assert col in predictions.columns, f"Missing prediction column: {col}"
        check_predictions("EVENT", predictions, expected_rows=len(model_input))

        probability_cols = [c for c in predictions.columns if c.startswith("prob_")]
        assert len(probability_cols) == len(model.labels), (
            f"Expected {len(model.labels)} probability columns, got {len(probability_cols)}"
        )

        probs = predictions[probability_cols].to_numpy(dtype=float)
        assert np.isfinite(probs).all(), "Non-finite event probabilities detected"
        assert ((probs >= 0.0) & (probs <= 1.0)).all(), "Event probabilities outside [0, 1]"

        probability_sums = predictions[probability_cols].sum(axis=1)
        assert np.allclose(probability_sums.to_numpy(dtype=float), 1.0, atol=1e-3), (
            f"Probability sums deviate from 1.0: min={probability_sums.min()}, max={probability_sums.max()}"
        )
        assert np.isfinite(predictions["confidence"]).all(), "Non-finite confidence values"
        assert ((predictions["confidence"] >= 0.0) & (predictions["confidence"] <= 1.0)).all(), "Confidence outside [0, 1]"

        print("\nProbability sum statistics:")
        print(probability_sums.describe().to_string())

        print("\nSimulated event_label distribution (informational only):")
        print(event_df["event_label"].value_counts().to_string())

        predictions.to_csv("reports/smoke_test/event_predictions.csv", index=False)

    run_test("EVENT", test_event, results)

    section("3. MODEL C — GROUNDWATER RECOVERY PREDICTION")

    def test_recovery() -> None:
        model = joblib.load("models/recovery_model.pkl")
        print("recovery loaded:", type(model).__name__)

        complete_df, censored_df = build_recovery_dataframe()
        print(
            f"recovery complete dataset: {complete_df.shape[0]} rows, {complete_df.shape[1]} columns "
            f"(censored/excluded events: {censored_df.shape[0]} rows)"
        )

        required_cols = list(model.features)
        check_feature_availability("recovery", required_cols, complete_df)

        model_input = complete_df[required_cols]
        predictions = model.predict(model_input)

        expected_cols = [
            "predicted_recovery_time_min",
            "lower_recovery_time_min",
            "upper_recovery_time_min",
        ]
        assert list(predictions.columns) == expected_cols, f"Unexpected columns: {list(predictions.columns)}"
        check_predictions("RECOVERY", predictions, expected_rows=len(model_input))

        lower = predictions["lower_recovery_time_min"].to_numpy(dtype=float)
        median = predictions["predicted_recovery_time_min"].to_numpy(dtype=float)
        upper = predictions["upper_recovery_time_min"].to_numpy(dtype=float)

        all_finite = bool(np.isfinite(lower).all() and np.isfinite(median).all() and np.isfinite(upper).all())
        all_nonnegative = bool((lower >= 0.0).all() and (median >= 0.0).all() and (upper >= 0.0).all())
        ordered = bool(((lower <= median) & (median <= upper)).all())

        print("\nSanity checks:")
        print("All predictions finite:", all_finite)
        print("All predictions nonnegative:", all_nonnegative)
        print("Quantile ordering valid:", ordered)

        assert all_finite, "Non-finite recovery predictions detected"
        assert all_nonnegative, "Negative recovery predictions detected"
        assert ordered, "Quantile ordering (lower <= predicted <= upper) violated"

        predictions.to_csv("reports/smoke_test/recovery_predictions.csv", index=False)

    run_test("RECOVERY", test_recovery, results)

    section("4. MODEL D — SEASONAL & REGIONAL ANALYSIS")

    def test_seasonal() -> None:
        seasonal_artifact = joblib.load("models/seasonal_model.pkl")
        print("seasonal loaded:", type(seasonal_artifact).__name__, "keys:", list(seasonal_artifact.keys()))
        analyzer = seasonal_artifact["analyzer"]

        seasonal_df, peer_base_map, well_base_map = build_seasonal_analysis_frame()
        print(
            f"seasonal dataset: {seasonal_df.shape[0]} rows, {seasonal_df.shape[1]} columns "
            f"(wells={len(well_base_map)}, peer_baselines={len(peer_base_map)})"
        )

        required_cols = ["well_id"] + SEASONAL_ANALYZER_INPUT_COLS
        check_feature_availability("seasonal", required_cols, seasonal_df)

        model_input = seasonal_df[required_cols]
        predictions = analyzer.predict(model_input)

        expected_cols = [
            "status",
            "local_anomaly_m",
            "peer_anomaly_m",
            "local_vs_peer_excess_m",
            "well_theil_sen_slope_m_per_day",
            "peer_theil_sen_slope_m_per_day",
            "well_mk_p_value",
            "peer_mk_p_value",
        ]
        assert list(predictions.columns) == expected_cols, f"Unexpected columns: {list(predictions.columns)}"
        check_predictions("SEASONAL", predictions, expected_rows=len(model_input))

        observed_statuses = set(predictions["status"].dropna().unique())
        assert observed_statuses.issubset(set(SEASONAL_OUTPUT_CLASSES)), (
            f"Invalid seasonal status values: {observed_statuses}"
        )
        assert predictions["status"].notna().all(), "Null status values found in seasonal predictions"
        assert np.isfinite(predictions["well_theil_sen_slope_m_per_day"]).all(), "Non-finite well slope"
        assert np.isfinite(predictions["peer_theil_sen_slope_m_per_day"]).all(), "Non-finite peer slope"

        print("\nSimulated regional_decline_indicator distribution (informational only):")
        print(seasonal_df["regional_decline_indicator"].value_counts(dropna=False).to_string())

        predictions.to_csv("reports/smoke_test/seasonal_predictions.csv", index=False)

    run_test("SEASONAL", test_seasonal, results)

    section("5. SMOKE TEST SUMMARY")
    for name, passed in results.items():
        print(f"- {name}: {'PASSED' if passed else 'FAILED'}")
    print("\nPrediction files, if successfully generated, are saved in: reports/smoke_test/")

    return 0 if all(results.values()) and len(results) == 4 else 1


if __name__ == "__main__":
    sys.exit(main())
