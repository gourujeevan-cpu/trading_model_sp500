"""Download and save SPY OHLCV data."""

from pathlib import Path

import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _flatten_yfinance_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Handle the MultiIndex format returned by some yfinance versions."""
    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [
            column[0] if isinstance(column, tuple) else column
            for column in data.columns.to_flat_index()
        ]
    return data


def download_spy_data(
    ticker: str = "SPY",
    start_date: str = "2010-01-01",
    end_date: str | None = None,
    raw_path: str | Path | None = None,
) -> pd.DataFrame:
    """Download daily SPY OHLCV data and optionally save it to CSV."""
    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError("No data was downloaded. Check the ticker or date range.")

    data = _flatten_yfinance_columns(data)
    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Downloaded data is missing columns: {missing_columns}")

    data = data[REQUIRED_COLUMNS].sort_index()

    if raw_path is not None:
        raw_path = Path(raw_path)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(raw_path)

    return data

