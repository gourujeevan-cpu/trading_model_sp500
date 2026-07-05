"""Model training helpers."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def split_time_series_data(
    data: pd.DataFrame,
    feature_columns: list[str],
    train_end: str = "2020-12-31",
    test_start: str = "2021-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data chronologically without shuffling."""
    train = data.loc[:train_end].copy()
    test = data.loc[test_start:].copy()

    if train.empty or test.empty:
        raise ValueError("Train or test set is empty. Check the date split.")

    return (
        train[feature_columns],
        test[feature_columns],
        train["target"],
        test["target"],
    )


def train_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """Train the requested Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)
    return model


def get_feature_importance(
    model: RandomForestClassifier,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Return sorted feature importances."""
    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    )
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)

