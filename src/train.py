"""Model training and evaluation for FX direction prediction."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from feature_engineering import FEATURE_COLUMNS, build_features, save_processed

TRAIN_RATIO = 0.8
RANDOM_STATE = 42


def chronological_split(
    df: pd.DataFrame, train_ratio: float = TRAIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically without shuffling.

    Args:
        df: Processed dataframe sorted by time.
        train_ratio: Fraction of rows used for training.

    Returns:
        Training and test dataframes.
    """
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def train_model(
    train_df: pd.DataFrame,
) -> XGBClassifier:
    """
    Train an XGBClassifier on feature columns.

    Args:
        train_df: Training dataframe with features and Target.

    Returns:
        Fitted classifier.
    """
    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["Target"]
    model = XGBClassifier(
        random_state=RANDOM_STATE,
        n_estimators=100,
        eval_metric="logloss",
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(
    model: XGBClassifier, test_df: pd.DataFrame
) -> dict[str, float]:
    """
    Evaluate model using classification metrics.

    Args:
        model: Fitted classifier.
        test_df: Test dataframe with features and Target.

    Returns:
        Dictionary of metric names to scores.
    """
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["Target"]
    predictions = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }


def save_model(model: XGBClassifier, path: str) -> None:
    """
    Save model and feature metadata to disk.

    Args:
        model: Fitted classifier.
        path: Output path for the pickle file.
    """
    bundle = {"model": model, "feature_columns": FEATURE_COLUMNS}
    joblib.dump(bundle, path)


def run_training(raw_data_path: str, model_path: str) -> dict[str, float]:
    """
    Run preprocessing, training, evaluation, and model persistence.

    Args:
        raw_data_path: Path to raw CSV data.
        model_path: Path to save the trained model.

    Returns:
        Evaluation metrics on the held-out test set.
    """
    project_root = Path(raw_data_path).resolve().parent.parent
    processed_path = project_root / "data" / "processed_fx_data.csv"

    df = build_features(raw_data_path)
    save_processed(df, str(processed_path))

    train_df, test_df = chronological_split(df)
    model = train_model(train_df)
    metrics = evaluate_model(model, test_df)
    save_model(model, model_path)
    return metrics


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "dirty_fx_data.csv"
    model_path = project_root / "model.pkl"
    results = run_training(str(raw_path), str(model_path))
    print("Evaluation metrics:")
    for name, value in results.items():
        print(f"  {name}: {value:.4f}")
    print(f"Model saved to {model_path}")
