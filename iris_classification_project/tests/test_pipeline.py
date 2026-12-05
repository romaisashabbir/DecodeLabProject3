from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import pytest

from src import predict as prediction_module
from src.train import build_pipeline, load_dataset


def test_dataset_shape():
    X, y, feature_names, class_names = load_dataset()
    assert X.shape == (150, 4)
    assert len(y) == 150
    assert len(feature_names) == 4
    assert len(class_names) == 3


def test_pipeline_has_scaler_and_classifier():
    pipeline = build_pipeline()
    assert "scaler" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps


def test_pipeline_can_fit_and_predict():
    X, y, _, _ = load_dataset()
    pipeline = build_pipeline()
    pipeline.set_params(classifier__n_neighbors=5)
    pipeline.fit(X, y)
    predictions = pipeline.predict(X.iloc[:5])
    assert len(predictions) == 5
    assert set(predictions).issubset(set(y.unique()))


@pytest.mark.parametrize(
    "measurements",
    [
        (0, 3.5, 1.4, 0.2),
        (-1, 3.5, 1.4, 0.2),
        (float("nan"), 3.5, 1.4, 0.2),
        (5.1, float("inf"), 1.4, 0.2),
    ],
)
def test_predict_rejects_invalid_measurements(measurements):
    with pytest.raises(ValueError):
        prediction_module.predict(*measurements)


def test_predict_requires_a_trained_model(tmp_path):
    missing_model = tmp_path / "missing.joblib"
    with patch.object(prediction_module, "MODEL_PATH", missing_model):
        with pytest.raises(FileNotFoundError, match="Run"):
            prediction_module.predict(5.1, 3.5, 1.4, 0.2)


def test_predict_returns_known_species(tmp_path):
    X, y, _, _ = load_dataset()
    model = build_pipeline().set_params(classifier__n_neighbors=5)
    model.fit(X, y)
    model_path = tmp_path / "iris_model.joblib"
    joblib.dump(model, model_path)

    with patch.object(prediction_module, "MODEL_PATH", model_path):
        result = prediction_module.predict(5.1, 3.5, 1.4, 0.2)

    assert result == "setosa"


def test_prediction_dataframe_uses_expected_feature_order():
    assert prediction_module.FEATURE_NAMES == [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
