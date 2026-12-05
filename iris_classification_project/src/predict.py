"""Predict an Iris class using the trained KNN pipeline."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "iris_knn_pipeline.joblib"

FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

CLASS_NAMES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}


def validate_measurements(values: tuple[float, float, float, float]) -> None:
    """Reject missing, non-finite, zero, or negative flower measurements."""
    labels = ["sepal length", "sepal width", "petal length", "petal width"]
    for label, value in zip(labels, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a number.")
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{label} must be a finite number greater than 0.")


def predict(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
) -> str:
    """Predict a species from four measurements in centimetres."""
    values = (sepal_length, sepal_width, petal_length, petal_width)
    validate_measurements(values)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python -m src.train` first."
        )

    try:
        model = joblib.load(MODEL_PATH)
    except (OSError, ValueError, EOFError) as exc:
        raise RuntimeError(
            "The saved model could not be loaded. Retrain it with "
            "`python -m src.train`."
        ) from exc

    features = pd.DataFrame([values], columns=FEATURE_NAMES)
    prediction = int(model.predict(features)[0])

    try:
        return CLASS_NAMES[prediction]
    except KeyError as exc:
        raise RuntimeError(
            f"The model returned an unknown class label: {prediction}"
        ) from exc


def positive_float(value: str) -> float:
    """Argparse converter for positive, finite measurements."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Enter a valid number.") from exc

    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Measurement must be greater than 0.")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Iris flower species.")
    parser.add_argument("--sepal-length", type=positive_float, required=True)
    parser.add_argument("--sepal-width", type=positive_float, required=True)
    parser.add_argument("--petal-length", type=positive_float, required=True)
    parser.add_argument("--petal-width", type=positive_float, required=True)
    args = parser.parse_args()

    try:
        result = predict(
            args.sepal_length,
            args.sepal_width,
            args.petal_length,
            args.petal_width,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Predicted class: {result}")


if __name__ == "__main__":
    main()
