
import joblib

paths = {
    "ANOMALY": "models/anomaly_model.pkl",
    "EVENT CLASSIFIER": "models/event_classifier.pkl",
    "RECOVERY": "models/recovery_model.pkl",
    "SEASONAL": "models/seasonal_model.pkl"
}

def inspect_object(obj, indent=0):
    prefix = " " * indent

    if isinstance(obj, dict):
        for key, value in obj.items():
            print(f"{prefix}{key}:")
            inspect_object(value, indent + 4)

    elif hasattr(obj, "__dict__"):
        print(f"{prefix}Class: {type(obj).__name__}")

        for key, value in vars(obj).items():
            if hasattr(value, "get_params"):
                print(f"{prefix}{key}: {type(value).__name__}")
                print(f"{prefix}Parameters: {value.get_params()}")

            elif isinstance(value, dict):
                print(f"{prefix}{key}:")
                inspect_object(value, indent + 4)

            else:
                print(f"{prefix}{key}: {value}")

    else:
        print(f"{prefix}{type(obj).__name__}: {obj}")


for name, path in paths.items():

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    try:
        model = joblib.load(path)
        inspect_object(model)

    except Exception as e:
        print("ERROR:", e)


print("\n\n========== PREDICTION INTERFACES ==========")

for name, path in paths.items():
    print(f"\n{name}")

    try:
        model = joblib.load(path)

        if isinstance(model, dict):
            for key, value in model.items():
                print(f"\n{key}: {type(value).__name__}")
                print("Methods:", [
                    method for method in dir(value)
                    if not method.startswith("_")
                    and method in [
                        "predict", "predict_proba",
                        "fit", "transform", "analyze",
                        "classify", "detect"
                    ]
                ])

        else:
            print("Methods:", [
                method for method in dir(model)
                if not method.startswith("_")
                and method in [
                    "predict", "predict_proba",
                    "fit", "transform", "analyze",
                    "classify", "detect"
                ]
            ])

    except Exception as e:
        print("ERROR:", e)

        import inspect

print("\n========== METHOD SIGNATURES ==========")

def show_signatures(obj, name):
    print(f"\n{name}: {type(obj).__name__}")

    for method_name in ["predict", "predict_proba", "analyze", "detect", "classify"]:
        method = getattr(obj, method_name, None)

        if callable(method):
            try:
                print(f"{method_name}{inspect.signature(method)}")
            except Exception:
                print(f"{method_name}: signature unavailable")


for name, path in paths.items():
    print("\n" + "=" * 60)
    print(name)

    try:
        model = joblib.load(path)

        if isinstance(model, dict):
            for key, value in model.items():
                show_signatures(value, key)
        else:
            show_signatures(model, name)

    except Exception as e:
        print("ERROR:", e)