"""Feature engineering for FX time-series data."""

from pathlib import Path

import numpy as np
import pandas as pd

from data_cleaning import clean_data, load_data

FEATURE_COLUMNS = ["Close", "Volume", "SMA20", "RSI"]
RSI_PERIOD = 14
SMA_PERIOD = 20


def calculate_sma(df: pd.DataFrame, period: int = SMA_PERIOD) -> pd.DataFrame:
    """
    Calculate simple moving average using only past prices.

    Args:
        df: Dataframe with a Close column.
        period: Rolling window size.

    Returns:
        Dataframe with an SMA column added.
    """
    # rolling() uses only current and past rows — no leakage.
    df["SMA20"] = df["Close"].rolling(window=period, min_periods=period).mean()
    return df


def calculate_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
    """
    Calculate RSI indicator from past price changes.

    Args:
        df: Dataframe with a Close column.
        period: RSI lookback period.

    Returns:
        Dataframe with an RSI column added.
    """
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target: 1 if next close is higher, else 0.

    The target uses the next period's close as a label only. It is never
    included in feature columns, so it does not leak into training features.

    Args:
        df: Dataframe with engineered features.

    Returns:
        Dataframe with Target column; last row removed (no future label).
    """
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    return df.iloc[:-1].reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add SMA, RSI, and target columns to cleaned data.

    Args:
        df: Cleaned FX dataframe.

    Returns:
        Dataframe with features and target ready for training.
    """
    df = calculate_sma(df)
    df = calculate_rsi(df)
    df = create_target(df)
    return df.dropna(subset=FEATURE_COLUMNS + ["Target"]).reset_index(drop=True)


def build_features(path: str) -> pd.DataFrame:
    """
    Run data cleaning and feature engineering pipeline.

    Args:
        path: Path to the raw CSV file.

    Returns:
        Processed dataframe ready for model training.
    """
    df = load_data(path)
    df = clean_data(df)
    return engineer_features(df)


def save_processed(df: pd.DataFrame, path: str) -> None:
    """
    Save processed dataframe to CSV.

    Args:
        df: Processed dataframe.
        path: Output file path.
    """
    df.to_csv(path, index=False)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "dirty_fx_data.csv"
    output_path = project_root / "data" / "processed_fx_data.csv"
    processed = build_features(str(raw_path))
    save_processed(processed, str(output_path))
    print(f"Saved {len(processed)} rows to {output_path}")
