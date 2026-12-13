import math
import os
from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf

MODEL_ROOT = Path(__file__).resolve().parent.parent / "models" / "cdc"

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
    return len(list(variables.glob("variables.data-*"))) > 0


def get_available_models():
    available = []
    models_folders = MODEL_ROOT.iterdir()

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

            path = MODEL_ROOT / model_folder.name / f"seed_{seed}"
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

    if set(values) != set(FEATURE_ORDER):
        raise ValueError("Please provide all 21 features")

    row = []
    for name in FEATURE_ORDER:
        
        try:
            value = float(values[name])
        except (TypeError, ValueError):
            raise ValueError(f"Enter a valid number for {name}") from None

        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Enter ش number for {name}")

        row.append(value)

    features = np.asarray([row], dtype=preprocessor["input_dtype"])
    normalizer = preprocessor["normalizer"]

    if getattr(normalizer, "n_features_in_", None) != len(FEATURE_ORDER):
        raise ValueError("The saved preprocessor has wrong features numbers")

    features = normalizer.transform(features).astype("float32")
    if features.shape != (1, len(FEATURE_ORDER)) or not np.isfinite(features).all():
        raise ValueError("Could not prepare feature values")

    return features


def predict(model_id, seed, values):
    path = MODEL_ROOT / model_id / f"seed_{seed}"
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
    prediction = model_cache["model"].serve(tf.convert_to_tensor(features)).numpy() 

    if tf.config.list_physical_devices("GPU"):
        mem = tf.config.experimental.get_memory_info("GPU:0")
        print(
            f"{model_id} | seed={seed} | "
            f"current={mem['current'] / 1024**2:.2f} MiB | "
            f"peak={mem['peak'] / 1024**2:.2f} MiB",
            flush=True,
        )

    if prediction.size != 1 or not np.isfinite(prediction).all():
        raise ValueError("The model did not return a valid prediction")

    probability = float(tf.math.sigmoid(prediction).numpy().reshape(-1)[0])
    class_id = int(round(probability))
    p0 = 1 - probability

    return {
        "class_id": class_id,
        "label": CLASS_LABELS[class_id],
        "p1": probability if class_id == 1 else p0,
    }