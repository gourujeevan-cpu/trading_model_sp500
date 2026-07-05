"""Classification and backtest metric utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, object]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true,
            y_pred,
            zero_division=0,
        ),
    }


def calculate_return_metrics(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> dict[str, float]:
    returns = returns.dropna()
    if returns.empty:
        raise ValueError("Return series is empty.")

    cumulative = (1 + returns).cumprod()
    total_return = cumulative.iloc[-1] - 1
    annualized_return = (1 + total_return) ** (periods_per_year / len(returns)) - 1
    annualized_volatility = returns.std() * np.sqrt(periods_per_year)
    sharpe_ratio = (
        np.sqrt(periods_per_year) * returns.mean() / returns.std()
        if returns.std() != 0
        else 0.0
    )
    drawdown = (cumulative / cumulative.cummax()) - 1
    active_returns = returns[returns != 0]
    win_rate = (active_returns > 0).mean() if not active_returns.empty else 0.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "maximum_drawdown": drawdown.min(),
        "win_rate": win_rate,
    }


def save_model_metrics(
    metrics: dict[str, object],
    output_path: str | Path,
    train_period: tuple[pd.Timestamp, pd.Timestamp],
    test_period: tuple[pd.Timestamp, pd.Timestamp],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = [
        "Random Forest Classification Metrics",
        "=" * 43,
        f"Training period: {train_period[0].date()} to {train_period[1].date()}",
        f"Test period: {test_period[0].date()} to {test_period[1].date()}",
        "",
        f"Accuracy:  {metrics['accuracy']:.4f}",
        f"Precision: {metrics['precision']:.4f}",
        f"Recall:    {metrics['recall']:.4f}",
        f"F1-score:  {metrics['f1_score']:.4f}",
        "",
        "Confusion Matrix",
        "Rows: actual class, columns: predicted class",
        str(metrics["confusion_matrix"]),
        "",
        "Classification Report",
        str(metrics["classification_report"]),
    ]
    output_path.write_text("\n".join(text), encoding="utf-8")


def save_backtest_metrics(
    summary: dict[str, float],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = [
        "Backtest Metrics",
        "=" * 16,
        f"Total return:                 {summary['total_return']:.2%}",
        f"Annualized return:            {summary['annualized_return']:.2%}",
        f"Annualized volatility:        {summary['annualized_volatility']:.2%}",
        f"Sharpe ratio:                 {summary['sharpe_ratio']:.4f}",
        f"Maximum drawdown:             {summary['maximum_drawdown']:.2%}",
        f"Win rate:                     {summary['win_rate']:.2%}",
        f"Number of trades:             {int(summary['number_of_trades'])}",
        "",
        f"Buy-and-hold return:          {summary['buy_and_hold_return']:.2%}",
        f"Strategy return before costs: {summary['strategy_return_before_costs']:.2%}",
        f"Strategy return after costs:  {summary['strategy_return_after_costs']:.2%}",
        f"Transaction cost per trade:   {summary['transaction_cost']:.2%}",
    ]
    output_path.write_text("\n".join(text), encoding="utf-8")

