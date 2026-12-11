import os
import re
import pandas as pd

files = [
    "src/training/train_anomaly.py",
    "src/training/train_event_classifier.py",
    "src/training/train_recovery.py",
    "src/training/train_seasonal.py",
]

print("=" * 75)
print("DATASET SIZES AND LABEL DISTRIBUTIONS")
print("=" * 75)

datasets = [
    "data/processed/well_fingerprint.csv",
    "data/events/extraction_recovery_events.csv",
    "data/processed/seasonal_groundwater.csv",
]

for path in datasets:
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"\n{path}")
        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        for col in ["event_label", "scenario_id", "feature_quality_flag",
                    "regional_decline_indicator", "data_source"]:
            if col in df.columns:
                print(f"\n{col} distribution:")
                print(df[col].value_counts(dropna=False).to_string())

print("\n" + "=" * 75)
print("FEATURE ENGINEERING AND TRAINING DATA PREPARATION")
print("=" * 75)

patterns = [
    "read_csv", "merge(", "join(", "groupby(",
    "rolling(", "shift(", "feature", "target",
    "dropna(", "train_test_split", "scenario_id",
    "actual_volume_litres", "volume_over_authorized_ratio",
    "local_anomaly_m", "peer_anomaly_m",
    "well_theil_sen_slope", "physics_time_estimate_min"
]

for path in files:
    if not os.path.exists(path):
        continue

    print("\n\n" + "#" * 75)
    print(path)
    print("#" * 75)

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    matched = set()

    for i, line in enumerate(lines):
        if any(pattern in line for pattern in patterns):
            for j in range(max(0, i - 2), min(len(lines), i + 3)):
                matched.add(j)

    for i in sorted(matched):
        print(f"{i + 1:4}: {lines[i].rstrip()}")