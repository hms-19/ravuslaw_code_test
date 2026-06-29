"""Data cleaning for FX time-series data."""

import pandas as pd

OUTLIER_IQR_FACTOR = 1.5


def load_data(path: str) -> pd.DataFrame:
    """
    Load FX price data from a CSV file.

    Args:
        path: Path to the CSV file.

    Returns:
        Raw dataframe with Timestamp, Close, and Volume columns.
    """
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


def cap_outliers(series: pd.Series, factor: float = OUTLIER_IQR_FACTOR) -> pd.Series:
    """
    Cap extreme values using the interquartile range method.

    Assumption: values outside Q1 - factor*IQR and Q3 + factor*IQR are outliers.

    Args:
        series: Numeric series to cap.
        factor: IQR multiplier for fence calculation.

    Returns:
        Series with outliers capped to fence boundaries.
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort, fill missing values, and cap outliers.

    Args:
        df: Raw FX dataframe.

    Returns:
        Cleaned dataframe sorted chronologically.
    """
    df = df.sort_values("Timestamp").reset_index(drop=True)
    # Forward fill preserves chronological order; no future values are used.
    df["Close"] = df["Close"].ffill()
    df["Volume"] = df["Volume"].ffill()
    df["Close"] = cap_outliers(df["Close"])
    df["Volume"] = cap_outliers(df["Volume"])
    return df
