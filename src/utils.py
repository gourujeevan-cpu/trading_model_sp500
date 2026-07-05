"""Project utilities and chart helpers."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def ensure_directories(paths: list[str | Path]) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def plot_price_chart(data: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(data.index, data["Adj Close"], linewidth=1.5)
    ax.set_title("SPY Adjusted Close Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Close Price (USD)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cumulative_returns(backtest: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        backtest.index,
        backtest["buy_and_hold_cumulative"] - 1,
        label="Buy-and-hold SPY",
        linewidth=1.5,
    )
    ax.plot(
        backtest.index,
        backtest["strategy_after_cost_cumulative"] - 1,
        label="Strategy after costs",
        linewidth=1.5,
    )
    ax.set_title("Cumulative Return: Strategy vs Buy-and-Hold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_drawdown(backtest: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(backtest.index, backtest["drawdown"], color="tab:red", linewidth=1.2)
    ax.fill_between(backtest.index, backtest["drawdown"], 0, color="tab:red", alpha=0.2)
    ax.set_title("Strategy Drawdown After Transaction Costs")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    feature_importance: pd.DataFrame,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = feature_importance.sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(ordered["feature"], ordered["importance"], color="tab:purple")
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

