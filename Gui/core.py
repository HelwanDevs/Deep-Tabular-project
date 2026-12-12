import math
import os
from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf

MODEL_ROOT = Path(__file__).resolve().parent.parent / "trained_models" / "cdc"

FEATURE_ORDER = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

CLASS_LABELS = {
    0: "No diabetes (class 0)",
    1: "Diabetes (class 1)",
}

model_cache = {"path": None, "preprocessor": None, "model": None}

FIELDS = {
    "Age": {"label": "Age group", "values": range(1, 14)},
    "Sex": {"label": "Sex (dataset code)", "values": (0, 1)},
    "BMI": {"label": "Body mass index", "minimum": 12, "maximum": 98},
    "GenHlth": {"label": "General health", "values": range(1, 6)},
    "MentHlth": {"label": "Poor mental health days / 30", "minimum": 0, "maximum": 30},
    "PhysHlth": {"label": "Poor physical health days / 30", "minimum": 0, "maximum": 30},
    "DiffWalk": {"label": "Difficulty walking", "values": (0, 1)},
    "HighBP": {"label": "High blood pressure", "values": (0, 1)},
    "HighChol": {"label": "High cholesterol", "values": (0, 1)},
    "CholCheck": {"label": "Cholesterol check (5 yr)", "values": (0, 1)},
    "Stroke": {"label": "History of stroke", "values": (0, 1)},
    "HeartDiseaseorAttack": {"label": "Heart disease / attack", "values": (0, 1)},
    "AnyHealthcare": {"label": "Healthcare coverage", "values": (0, 1)},
    "NoDocbcCost": {"label": "Could not see doctor due to cost", "values": (0, 1)},
    "Smoker": {"label": "Smoked 100+ cigarettes", "values": (0, 1)},
    "PhysActivity": {"label": "Physical activity", "values": (0, 1)},
    "Fruits": {"label": "Fruit daily", "values": (0, 1)},
    "Veggies": {"label": "Vegetables daily", "values": (0, 1)},
    "HvyAlcoholConsump": {"label": "Heavy alcohol use", "values": (0, 1)},
    "Education": {"label": "Education", "values": range(1, 7)},
    "Income": {"label": "Household income (USD)", "values": range(1, 9)},
}


def get_model_path(model_id, seed):
    path = MODEL_ROOT / model_id / f"seed_{seed}"
    if not path.is_dir():
        raise ValueError("Unknown model")
    return path


def model_files_exist(path):
    required_files = [
        "preprocessor.joblib",
        "saved_model/saved_model.pb",
        "saved_model/variables/variables.index",
    ]

    for name in required_files:
        if not (path / name).is_file():
            return False

    variables = path / "saved_model/variables"
    return bool(list(variables.glob("variables.data-*")))


def get_available_models():
    available = []
    models_folders = sorted(MODEL_ROOT.iterdir())

    for model_folder in models_folders:
        if not model_folder.is_dir():
            continue

        seeds = []
        seed_folders = sorted(model_folder.glob("seed_*"))

        for seed_folder in seed_folders:
            if not seed_folder.is_dir():
                continue

            try:
                seed = int(seed_folder.name.split("_", 1)[1])
            except ValueError:
                continue

            path = get_model_path(model_folder.name, seed)
            if not model_files_exist(path):
                continue

            seeds.append(seed)

        if seeds:
            available.append(
                {
                    "id": model_folder.name,
                    "label": model_folder.name.replace("_", " ").title(),
                    "seeds": seeds,
                }
            )

    default_model = available[0]["id"] if available else None
    default_seed = available[0]["seeds"][0] if available else None

    return {
        "models": available,
        "default_model": default_model,
        "default_seed": default_seed,
        "status": "Available models loaded",
    }


def prepare_features(values, preprocessor):

    if set(values) != set(FIELDS):
        raise ValueError("Please provide all 21 features")

    row = []
    for name in FEATURE_ORDER:
        field = FIELDS[name]

        try:
            value = float(values[name])
        except (TypeError, ValueError):
            raise ValueError(f"Enter a valid number for {field['label']}") from None

        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Enter a whole number for {field['label']}")

        if "values" in field:
            valid = value in field["values"]
        else:
            valid = field["minimum"] <= value <= field["maximum"]

        if not valid:
            raise ValueError(f"Value is out of range for {field['label']}")

        row.append(value)

    features = np.asarray([row], dtype=preprocessor["input_dtype"])
    normalizer = preprocessor["normalizer"]

    if getattr(normalizer, "n_features_in_", None) != len(FEATURE_ORDER):
        raise ValueError("The saved preprocessor has the wrong number of features")

    features = normalizer.transform(features).astype("float32")
    if features.shape != (1, len(FEATURE_ORDER)) or not np.isfinite(features).all():
        raise ValueError("Could not prepare the feature values")

    return features


def predict_features(model_id, seed, values):
    path = get_model_path(model_id, seed)
    if not model_files_exist(path):
        raise FileNotFoundError(f"Model files are missing: {path}")

    if model_cache["path"] != path:
        preprocessor = joblib.load(path / "preprocessor.joblib")
        model = tf.saved_model.load(str(path / "saved_model"))

        if not callable(getattr(model, "serve", None)):
            raise ValueError("The saved model has no serve function")

        model_cache["path"] = path
        model_cache["preprocessor"] = preprocessor
        model_cache["model"] = model

    features = prepare_features(values, model_cache["preprocessor"])
    logits = model_cache["model"].serve(tf.convert_to_tensor(features)).numpy()

    if logits.size != 1 or not np.isfinite(logits).all():
        raise ValueError("The model did not return a valid prediction")

    probability = float(tf.math.sigmoid(logits).numpy().reshape(-1)[0])
    class_id = int(round(probability))
    p0 = 1 - probability

    return {
        "class_id": class_id,
        "label": CLASS_LABELS[class_id],
        "p1": probability if class_id == 1 else p0,
    }
