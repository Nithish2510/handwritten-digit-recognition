"""Training and inference helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .data import FEATURE_COUNT, IMAGE_SIZE, PIXEL_MAX, load_digit_data

DEFAULT_ARTIFACT_DIR = Path("artifacts")
MODEL_FILENAME = "digit_model.joblib"
METRICS_FILENAME = "metrics.json"


def build_model(random_state: int = 42) -> SVC:
    """Build a probabilistic RBF support vector classifier."""
    return SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=random_state)


def train_and_save(artifact_dir: Path = DEFAULT_ARTIFACT_DIR, random_state: int = 42) -> dict[str, Any]:
    """Train the classifier, score a held-out split, and save artifacts."""
    features, labels = load_digit_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=random_state,
        stratify=labels,
    )

    model = build_model(random_state=random_state)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics: dict[str, Any] = {
        "dataset": "scikit_learn_digits",
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "pixel_range": [0, PIXEL_MAX],
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=list(range(10))).tolist(),
        "random_state": random_state,
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / MODEL_FILENAME)
    (artifact_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def load_model(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> SVC:
    """Load a model previously saved by :func:`train_and_save`."""
    model_path = artifact_dir / MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run the train command first.")
    return joblib.load(model_path)


def normalize_pixels(payload: Any) -> np.ndarray:
    """Validate and normalize one 8×8 matrix or flat 64-value image."""
    if isinstance(payload, dict):
        if "pixels" not in payload:
            raise ValueError("JSON object must contain a 'pixels' field.")
        payload = payload["pixels"]

    array = np.asarray(payload, dtype=np.float32)
    if array.shape == (IMAGE_SIZE, IMAGE_SIZE):
        array = array.reshape(FEATURE_COUNT)
    elif array.shape != (FEATURE_COUNT,):
        raise ValueError("Pixels must be an 8×8 matrix or a flat array with 64 values.")
    if not np.isfinite(array).all():
        raise ValueError("Pixel values must be finite numbers.")
    if (array < 0).any() or (array > PIXEL_MAX).any():
        raise ValueError(f"Pixel values must be between 0 and {PIXEL_MAX}.")
    return (array / PIXEL_MAX).reshape(1, FEATURE_COUNT)


def predict_digit(payload: Any, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> dict[str, Any]:
    """Predict a digit and return the model's estimated confidence."""
    model = load_model(artifact_dir)
    pixels = normalize_pixels(payload)
    probabilities = model.predict_proba(pixels)[0]
    digit = int(model.predict(pixels)[0])
    return {"digit": digit, "confidence": round(float(probabilities[digit]), 4)}
