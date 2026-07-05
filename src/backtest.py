"""Long-only strategy backtest based on model predictions."""

import numpy as np
import pandas as pd

from src.metrics import calculate_return_metrics


def run_backtest(
    test_data: pd.DataFrame,
    predictions: np.ndarray,
    transaction_cost: float = 0.001,
) -> pd.DataFrame:
    """Create shifted positions and strategy returns."""
    if len(test_data) != len(predictions):
        raise ValueError("test_data and predictions must have the same length.")

    backtest = test_data[["Adj Close"]].copy()
    backtest["prediction"] = pd.Series(predictions, index=backtest.index).astype(int)
    backtest["position"] = backtest["prediction"].shift(1).fillna(0)
    backtest["market_return"] = backtest["Adj Close"].pct_change().fillna(0)
    backtest["strategy_return"] = backtest["position"] * backtest["market_return"]
    backtest["trade"] = backtest["position"].diff().abs().fillna(backtest["position"])
    backtest["strategy_return_after_cost"] = (
        backtest["strategy_return"] - backtest["trade"] * transaction_cost
    )

    backtest["buy_and_hold_cumulative"] = (1 + backtest["market_return"]).cumprod()
    backtest["strategy_cumulative"] = (1 + backtest["strategy_return"]).cumprod()
    backtest["strategy_after_cost_cumulative"] = (
        1 + backtest["strategy_return_after_cost"]
    ).cumprod()
    backtest["drawdown"] = (
        backtest["strategy_after_cost_cumulative"]
        / backtest["strategy_after_cost_cumulative"].cummax()
    ) - 1
    return backtest


def summarize_backtest(
    backtest: pd.DataFrame,
    transaction_cost: float = 0.001,
) -> dict[str, float]:
    metrics = calculate_return_metrics(backtest["strategy_return_after_cost"])
    return {
        **metrics,
        "number_of_trades": float(backtest["trade"].sum()),
        "buy_and_hold_return": backtest["buy_and_hold_cumulative"].iloc[-1] - 1,
        "strategy_return_before_costs": backtest["strategy_cumulative"].iloc[-1] - 1,
        "strategy_return_after_costs": (
            backtest["strategy_after_cost_cumulative"].iloc[-1] - 1
        ),
        "transaction_cost": transaction_cost,
    }

