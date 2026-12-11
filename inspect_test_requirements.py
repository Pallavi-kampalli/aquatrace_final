import os
import joblib
import inspect
import pandas as pd

models = {
    "ANOMALY": "models/anomaly_model.pkl",
    "EVENT": "models/event_classifier.pkl",
    "RECOVERY": "models/recovery_model.pkl",
    "SEASONAL": "models/seasonal_model.pkl"
}


def show_source(obj, method_name):
    method = getattr(type(obj), method_name, None)

    if method is None:
        return

    print(f"\n--- {type(obj).__name__}.{method_name} ---")

    try:
        print(inspect.getsource(method))
    except Exception as e:
        print("Source unavailable:", e)


print("\n" + "=" * 75)
print("1. MODEL INPUT REQUIREMENTS")
print("=" * 75)

for name, path in models.items():

    print(f"\n\n### {name}")

    model = joblib.load(path)

    if name == "SEASONAL":
        objects = [model["analyzer"]]
    else:
        objects = [model]

    for obj in objects:

        print("\nClass:", type(obj).__name__)

        if hasattr(obj, "features"):
            print("Features:", obj.features)

        if hasattr(obj, "required_features"):
            print("Required features:", obj.required_features)

        for method in [
            "_normalize_frame",
            "_align_features",
            "predict",
            "_invert"
        ]:
            show_source(obj, method)


print("\n\n" + "=" * 75)
print("2. AVAILABLE DATASETS")
print("=" * 75)

for root, dirs, files in os.walk("."):

    dirs[:] = [
        d for d in dirs
        if d not in {".git", "__pycache__", ".venv", "venv"}
    ]

    for filename in files:

        if filename.lower().endswith(
            (".csv", ".parquet", ".xlsx")
        ):

            path = os.path.join(root, filename)

            print("\nFile:", path)

            try:

                if filename.endswith(".csv"):
                    df = pd.read_csv(path, nrows=5)

                elif filename.endswith(".parquet"):
                    df = pd.read_parquet(path).head(5)

                else:
                    df = pd.read_excel(path, nrows=5)

                print("Columns:", list(df.columns))
                print("Sample rows:")
                print(df.head(2).to_string(index=False))

            except Exception as e:
                print("Could not inspect:", e)