"""Run the full SPY Random Forest trading research pipeline."""

from pathlib import Path

from src.backtest import run_backtest, summarize_backtest
from src.data_loader import download_spy_data
from src.features import FEATURE_COLUMNS, create_features, save_features
from src.metrics import (
    calculate_classification_metrics,
    save_backtest_metrics,
    save_model_metrics,
)
from src.model import (
    get_feature_importance,
    split_time_series_data,
    train_random_forest,
)
from src.utils import (
    ensure_directories,
    plot_cumulative_returns,
    plot_drawdown,
    plot_feature_importance,
    plot_price_chart,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

RAW_DATA_PATH = DATA_RAW_DIR / "spy_ohlcv.csv"
FEATURE_DATA_PATH = DATA_PROCESSED_DIR / "spy_features.csv"
MODEL_METRICS_PATH = RESULTS_DIR / "model_metrics.txt"
BACKTEST_METRICS_PATH = RESULTS_DIR / "backtest_metrics.txt"
FEATURE_IMPORTANCE_PATH = RESULTS_DIR / "feature_importance.csv"

TICKER = "SPY"
START_DATE = "2010-01-01"
END_DATE = None
TRANSACTION_COST = 0.001


def main() -> None:
    ensure_directories([DATA_RAW_DIR, DATA_PROCESSED_DIR, CHARTS_DIR, RESULTS_DIR])

    print("Downloading SPY OHLCV data...")
    raw_data = download_spy_data(
        ticker=TICKER,
        start_date=START_DATE,
        end_date=END_DATE,
        raw_path=RAW_DATA_PATH,
    )

    print("Creating technical indicators and target variable...")
    feature_data = create_features(raw_data)
    save_features(feature_data, FEATURE_DATA_PATH)

    print("Splitting data into train and test periods...")
    x_train, x_test, y_train, y_test = split_time_series_data(
        feature_data,
        FEATURE_COLUMNS,
    )

    print("Training Random Forest classifier...")
    model = train_random_forest(x_train, y_train)

    print("Evaluating classification performance...")
    predictions = model.predict(x_test)
    classification_metrics = calculate_classification_metrics(y_test, predictions)
    save_model_metrics(
        classification_metrics,
        MODEL_METRICS_PATH,
        train_period=(x_train.index.min(), x_train.index.max()),
        test_period=(x_test.index.min(), x_test.index.max()),
    )

    feature_importance = get_feature_importance(model, FEATURE_COLUMNS)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    print("Running long-only strategy backtest...")
    test_data = feature_data.loc[x_test.index].copy()
    backtest = run_backtest(test_data, predictions, transaction_cost=TRANSACTION_COST)
    backtest_summary = summarize_backtest(backtest, transaction_cost=TRANSACTION_COST)
    save_backtest_metrics(backtest_summary, BACKTEST_METRICS_PATH)

    print("Creating charts...")
    plot_price_chart(raw_data, CHARTS_DIR / "spy_price_chart.png")
    plot_cumulative_returns(backtest, CHARTS_DIR / "strategy_vs_buy_and_hold.png")
    plot_drawdown(backtest, CHARTS_DIR / "drawdown_chart.png")
    plot_feature_importance(feature_importance, CHARTS_DIR / "feature_importance_chart.png")

    print("\nPipeline complete.")
    print(f"Raw data saved to: {RAW_DATA_PATH}")
    print(f"Processed feature data saved to: {FEATURE_DATA_PATH}")
    print(f"Model metrics saved to: {MODEL_METRICS_PATH}")
    print(f"Backtest metrics saved to: {BACKTEST_METRICS_PATH}")
    print(f"Feature importance saved to: {FEATURE_IMPORTANCE_PATH}")
    print(f"Charts saved to: {CHARTS_DIR}")
    print("\nKey backtest metrics after transaction costs:")
    print(f"Total return: {backtest_summary['total_return']:.2%}")
    print(f"Annualized return: {backtest_summary['annualized_return']:.2%}")
    print(f"Annualized volatility: {backtest_summary['annualized_volatility']:.2%}")
    print(f"Sharpe ratio: {backtest_summary['sharpe_ratio']:.4f}")
    print(f"Maximum drawdown: {backtest_summary['maximum_drawdown']:.2%}")
    print(f"Number of trades: {int(backtest_summary['number_of_trades'])}")


if __name__ == "__main__":
    main()

