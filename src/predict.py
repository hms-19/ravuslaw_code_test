"""Helper functions for model inference."""

from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier


def load_model(path: str) -> dict:
    """
    Load a trained model bundle from disk.

    Args:
        path: Path to the model pickle file.

    Returns:
        Dictionary with model and feature_columns keys.
    """
    return joblib.load(path)


def prepare_features(features: dict[str, float], feature_columns: list[str]) -> pd.DataFrame:
    """
    Build a single-row feature dataframe for prediction.

    Args:
        features: Mapping of feature name to value.
        feature_columns: Expected feature column names.

    Returns:
        One-row dataframe aligned to model feature order.
    """
    missing = set(feature_columns) - set(features.keys())
    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")
    row = {col: features[col] for col in feature_columns}
    return pd.DataFrame([row])


def predict_direction(
    model: XGBClassifier,
    features: dict[str, float],
    feature_columns: list[str],
) -> dict[str, int | float]:
    """
    Predict FX price direction from input features.

    Args:
        model: Fitted classifier.
        features: Input feature values.
        feature_columns: Column order used during training.

    Returns:
        Prediction label and probability for the positive class.
    """
    x = prepare_features(features, feature_columns)
    prediction = int(model.predict(x)[0])
    probability = float(model.predict_proba(x)[0][1])
    return {"prediction": prediction, "probability": probability}


def predict_from_bundle(bundle: dict, features: dict[str, float]) -> dict[str, int | float]:
    """
    Run prediction using a loaded model bundle.

    Args:
        bundle: Model bundle from load_model.
        features: Input feature values.

    Returns:
        Prediction label and probability.
    """
    return predict_direction(
        model=bundle["model"],
        features=features,
        feature_columns=bundle["feature_columns"],
    )


def default_model_path() -> str:
    """
    Return the default model path relative to project root.

    Returns:
        Absolute path to model.pkl.
    """
    return str(Path(__file__).resolve().parent.parent / "model.pkl")
