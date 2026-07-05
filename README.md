# Random Forest Trading Model for S&P 500 Movement Prediction

This project predicts whether the S&P 500 will move higher over the next 5 trading days using daily SPY ETF OHLCV data, technical indicators, and a Random Forest classifier. Predictions are converted into a simple long-only strategy: hold SPY when the model predicts a positive 5-day return, otherwise stay in cash.

SPY is used as a tradable proxy for the S&P 500 because the index itself cannot be bought or sold directly. SPY tracks the index closely, has reliable OHLCV data, and is actively traded.

## Project Structure

```text
trading_model_sp500/
|-- data/
|   |-- raw/
|   `-- processed/
|-- outputs/
|   |-- charts/
|   `-- results/
|-- src/
|   |-- data_loader.py
|   |-- features.py
|   |-- model.py
|   |-- backtest.py
|   |-- metrics.py
|   `-- utils.py
|-- notebooks/
|   |-- exploration.ipynb
|   `-- trading_model_sp500_full_pipeline.ipynb
|-- main.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Data

The project downloads daily OHLCV data for SPY from Yahoo Finance using `yfinance`, starting on `2010-01-01` and ending at the latest available date.

OHLCV means open, high, low, close, and volume. Adjusted Close is used for returns and feature engineering because it accounts for dividends and splits.

## Features

The model uses momentum, moving average, volatility, and volume features:

- `return_1d`, `return_5d`, `return_10d`, `return_20d`
- `ma_10`, `ma_20`, `ma_50`, `ma_200`
- `price_to_ma10`, `price_to_ma20`, `price_to_ma50`, `price_to_ma200`
- `volatility_10`, `volatility_20`, `volatility_50`
- `volume_change`, `volume_ma_20`, `volume_to_ma20`

All features are based only on current or historical data. Future information is not used in the features.

## Target Variable

```text
future_return_5d = Adjusted Close shifted -5 / current Adjusted Close - 1
target = 1 if future_return_5d > 0, otherwise 0
```

## Train-Test Split

The split is chronological:

- Training data: `2010-01-01` to `2020-12-31`
- Test data: `2021-01-01` onward

A random split is not used because financial data is ordered through time. Random shuffling can leak future market behavior into the training set.

## Model

The project trains a `RandomForestClassifier` with:

```python
RandomForestClassifier(
    n_estimators=300,
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    class_weight="balanced",
)
```

The pipeline saves classification metrics, a confusion matrix, a classification report, and feature importances.

## Trading Strategy

- Prediction `1`: hold SPY
- Prediction `0`: stay in cash
- `prediction.shift(1)` is used before returns are calculated to avoid look-ahead bias
- Transaction cost is simplified as `0.001` per trade
- Benchmark is buy-and-hold SPY

## Backtest Metrics

The backtest reports total return, annualized return, annualized volatility, Sharpe ratio, maximum drawdown, win rate, number of trades, buy-and-hold return, strategy return before costs, and strategy return after costs.

## Jupyter Notebook

Open this notebook on GitHub for the full rendered project:

```text
notebooks/trading_model_sp500_full_pipeline.ipynb
```

To run it locally:

```bash
jupyter notebook notebooks/trading_model_sp500_full_pipeline.ipynb
```

## Run From Python

```bash
pip install -r requirements.txt
python main.py
```

## Limitations

- This is a research project, not financial advice.
- Past performance does not guarantee future performance.
- Transaction costs and slippage are simplified.
- The model may overfit historical data.
- The strategy is long-only and does not short the market.
- Macro variables, interest rates, earnings, and sentiment are not included.

