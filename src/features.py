"""Feature engineering for the SPY movement prediction model."""

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "ma_10",
    "ma_20",
    "ma_50",
    "ma_200",
    "price_to_ma10",
    "price_to_ma20",
    "price_to_ma50",
    "price_to_ma200",
    "volatility_10",
    "volatility_20",
    "volatility_50",
    "volume_change",
    "volume_ma_20",
    "volume_to_ma20",
]


def _prepare_index(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"])
        data = data.set_index("Date")
    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"
    return data.sort_index()


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create past-looking indicators and a 5-trading-day forward target."""
    df = _prepare_index(data)
    price = df["Adj Close"]
    volume = df["Volume"]

    df["return_1d"] = price.pct_change(1)
    df["return_5d"] = price.pct_change(5)
    df["return_10d"] = price.pct_change(10)
    df["return_20d"] = price.pct_change(20)

    for window in [10, 20, 50, 200]:
        df[f"ma_{window}"] = price.rolling(window=window, min_periods=window).mean()
        df[f"price_to_ma{window}"] = (price / df[f"ma_{window}"]) - 1

    for window in [10, 20, 50]:
        df[f"volatility_{window}"] = (
            df["return_1d"].rolling(window=window, min_periods=window).std()
        )

    df["volume_change"] = volume.pct_change(1)
    df["volume_ma_20"] = volume.rolling(window=20, min_periods=20).mean()
    df["volume_to_ma20"] = (volume / df["volume_ma_20"]) - 1

    df["future_return_5d"] = (price.shift(-5) / price) - 1
    df["target"] = np.where(
        df["future_return_5d"].isna(),
        np.nan,
        (df["future_return_5d"] > 0).astype(int),
    )

    required_columns = FEATURE_COLUMNS + ["future_return_5d", "target"]
    df = df.dropna(subset=required_columns).copy()
    df["target"] = df["target"].astype(int)
    return df


def save_features(features: pd.DataFrame, processed_path: str | Path) -> None:
    processed_path = Path(processed_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(processed_path)

