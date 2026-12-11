import joblib
import inspect

paths = {
    "ANOMALY": "models/anomaly_model.pkl",
    "EVENT CLASSIFIER": "models/event_classifier.pkl",
    "RECOVERY": "models/recovery_model.pkl",
    "SEASONAL": "models/seasonal_model.pkl"
}

def inspect_methods(obj, name):
    print("\n" + "=" * 70)
    print(name, "-", type(obj).__name__)
    print("Defined in:", inspect.getfile(type(obj)))

    for method_name in ["predict", "predict_proba"]:
        method = getattr(type(obj), method_name, None)

        if method is not None:
            print(f"\n--- {method_name}() SOURCE ---")

            try:
                print(inspect.getsource(method))
            except Exception as e:
                print("Could not retrieve source:", e)


for name, path in paths.items():
    print("\n\n", "#" * 70)
    print(name)

    try:
        model = joblib.load(path)

        if isinstance(model, dict):
            for key, value in model.items():
                # Skip ordinary sklearn pipelines
                if key == "gb_comparison_pipeline":
                    continue

                if hasattr(value, "predict"):
                    inspect_methods(value, key)

        else:
            inspect_methods(model, name)

    except Exception as e:
        print("ERROR:", e)