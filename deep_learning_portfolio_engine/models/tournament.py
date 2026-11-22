"""Chronological classical-model comparison with portfolio-aware selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)

from deep_learning_portfolio_engine.backtest import (
    calculate_performance_metrics,
    run_backtest,
)


@dataclass
class ModelTournamentResult:
    """Validation champion and its untouched final-test evaluation."""

    winner: str
    leaderboard: pd.DataFrame
    validation_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    test_metrics: dict[str, float]
    estimator: RegressorMixin
    feature_columns: tuple[str, ...]


def _candidate_models(random_state: int) -> dict[str, RegressorMixin]:
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=random_state,
        ),
    }


def _prediction_frame(
    rows: pd.DataFrame,
    predictions: np.ndarray,
    target_column: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": rows["date"].to_numpy(),
            "ticker": rows["ticker"].to_numpy(),
            "signal": predictions,
            "asset_return": rows[target_column].to_numpy(),
        }
    )


def _evaluate_predictions(
    predictions: pd.DataFrame,
    top_k: int,
    transaction_cost_bps: float,
) -> dict[str, float]:
    daily = run_backtest(
        predictions,
        top_k=top_k,
        transaction_cost_bps=transaction_cost_bps,
    )
    return calculate_performance_metrics(daily["net_return"])


def run_classical_model_tournament(
    data: pd.DataFrame,
    target_column: str = "target_1d",
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    top_k: int = 5,
    transaction_cost_bps: float = 10.0,
    random_state: int = 42,
) -> ModelTournamentResult:
    """Compare three regressors and select by validation net Sharpe.

    Dates are split chronologically into train, validation, and test partitions.
    The validation period selects the champion; the final test period is used
    only once to report that champion's held-out performance.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("data must not be empty")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must sum to less than 1")
    required = {"date", "ticker", target_column}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_localize(None)
    if frame["date"].isna().any():
        raise ValueError("date must contain valid timestamps")
    frame["ticker"] = frame["ticker"].astype("string").str.strip().str.upper()
    if frame["ticker"].isna().any() or frame["ticker"].eq("").any():
        raise ValueError("ticker values must not be empty")
    if frame.duplicated(["date", "ticker"]).any():
        raise ValueError("data must contain at most one row per date and ticker")

    excluded = {"date", "ticker", target_column}
    feature_columns = tuple(
        column
        for column in frame.select_dtypes(include=[np.number, "bool"]).columns
        if column not in excluded and not column.startswith("target_")
    )
    if not feature_columns:
        raise ValueError("data must contain at least one numeric feature column")
    frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    valid_rows = frame[target_column].notna()
    valid_rows &= np.isfinite(frame[target_column].fillna(0).to_numpy(dtype=float))
    valid_rows &= np.isfinite(frame.loc[:, feature_columns].to_numpy(dtype=float)).all(axis=1)
    frame = frame.loc[valid_rows].sort_values(["date", "ticker"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows have finite features and targets")

    unique_dates = pd.Index(frame["date"].drop_duplicates().sort_values())
    if len(unique_dates) < 5:
        raise ValueError("At least five distinct dates are required for chronological evaluation")
    train_end = int(len(unique_dates) * (1 - validation_fraction - test_fraction))
    validation_end = int(len(unique_dates) * (1 - test_fraction))
    if train_end < 2 or validation_end <= train_end or validation_end >= len(unique_dates):
        raise ValueError("Date fractions must leave non-empty train, validation, and test periods")
    train_dates = unique_dates[:train_end]
    validation_dates = unique_dates[train_end:validation_end]
    test_dates = unique_dates[validation_end:]

    train = frame.loc[frame["date"].isin(train_dates)]
    validation = frame.loc[frame["date"].isin(validation_dates)]
    test = frame.loc[frame["date"].isin(test_dates)]
    features = frame.loc[:, feature_columns]
    train_x = features.loc[train.index]
    validation_x = features.loc[validation.index]
    test_x = features.loc[test.index]

    leaderboard_rows: list[dict[str, float | str]] = []
    validation_predictions: dict[str, pd.DataFrame] = {}
    models = _candidate_models(random_state)
    for name, model in models.items():
        model.fit(train_x, train[target_column])
        predicted = model.predict(validation_x)
        prediction_frame = _prediction_frame(validation, predicted, target_column)
        portfolio_metrics = _evaluate_predictions(
            prediction_frame, top_k, transaction_cost_bps
        )
        validation_predictions[name] = prediction_frame
        leaderboard_rows.append(
            {
                "model": name,
                "validation_net_sharpe": portfolio_metrics["sharpe_ratio"],
                "validation_net_return": portfolio_metrics["total_return"],
                "validation_rmse": float(
                    np.sqrt(np.mean(np.square(predicted - validation[target_column].to_numpy())))
                ),
                "validation_mae": float(
                    np.mean(np.abs(predicted - validation[target_column].to_numpy()))
                ),
            }
        )

    leaderboard = pd.DataFrame(leaderboard_rows)
    if not np.isfinite(leaderboard["validation_net_sharpe"].to_numpy(dtype=float)).any():
        raise ValueError("No model produced a finite validation net Sharpe ratio")
    leaderboard = leaderboard.sort_values(
        ["validation_net_sharpe", "validation_net_return", "validation_rmse"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    winner = str(leaderboard.loc[0, "model"])

    final_estimator = models[winner]
    training_and_validation = pd.concat([train, validation]).sort_values(["date", "ticker"])
    final_estimator.fit(
        features.loc[training_and_validation.index],
        training_and_validation[target_column],
    )
    test_signal = final_estimator.predict(test_x)
    test_predictions = _prediction_frame(test, test_signal, target_column)
    test_portfolio_metrics = _evaluate_predictions(
        test_predictions, top_k, transaction_cost_bps
    )
    test_actual = test[target_column].to_numpy(dtype=float)
    test_metrics = {
        "rmse": float(np.sqrt(np.mean(np.square(test_signal - test_actual)))),
        "mae": float(np.mean(np.abs(test_signal - test_actual))),
        **{
            f"net_{name}": value
            for name, value in test_portfolio_metrics.items()
        },
    }

    return ModelTournamentResult(
        winner=winner,
        leaderboard=leaderboard,
        validation_predictions=validation_predictions[winner],
        test_predictions=test_predictions,
        test_metrics=test_metrics,
        estimator=final_estimator,
        feature_columns=feature_columns,
    )


def predict_latest_classical(
    data: pd.DataFrame,
    result: ModelTournamentResult,
    target_column: str = "target_1d",
) -> pd.DataFrame:
    """Refit the selected classical model on all labeled history and forecast latest rows."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    required = {"date", "ticker", target_column, *result.feature_columns}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_localize(None)
    if frame["date"].isna().any():
        raise ValueError("date must contain valid timestamps")
    frame["ticker"] = frame["ticker"].astype("string").str.strip().str.upper()
    frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
    for column in result.feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)

    features = frame.loc[:, result.feature_columns]
    features = features.replace([np.inf, -np.inf], np.nan)
    frame.loc[:, result.feature_columns] = features
    feature_is_finite = np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
    target_is_finite = np.isfinite(frame[target_column].fillna(0).to_numpy(dtype=float))
    labeled = frame.loc[frame[target_column].notna() & feature_is_finite & target_is_finite]
    if labeled.empty:
        raise ValueError("No labeled rows are available to refit the selected model")
    feature_medians = labeled.loc[:, result.feature_columns].median()
    if not np.isfinite(feature_medians.to_numpy(dtype=float)).all():
        raise ValueError("Selected model features have no finite labeled values for imputation")

    latest_date = frame["date"].max()
    latest = frame.loc[frame["date"].eq(latest_date)].sort_values("ticker")
    if latest.empty:
        raise ValueError("No rows are available for the latest market session")
    expected_tickers = set(frame["ticker"].dropna().unique())
    if set(latest["ticker"].unique()) != expected_tickers:
        raise ValueError("Latest market session is missing one or more ticker rows")

    latest_features = latest.loc[:, result.feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    imputed_feature_count = latest_features.isna().sum(axis=1)
    latest_features = latest_features.fillna(feature_medians)
    if not np.isfinite(latest_features.to_numpy(dtype=float)).all():
        raise ValueError("Latest model features remain non-finite after labeled-history imputation")

    estimator = clone(result.estimator)
    estimator.fit(labeled.loc[:, result.feature_columns], labeled[target_column])
    predictions = estimator.predict(latest_features)
    return pd.DataFrame(
        {
            "date": latest["date"].to_numpy(),
            "ticker": latest["ticker"].to_numpy(),
            "signal": predictions,
            "imputed_feature_count": imputed_feature_count.to_numpy(dtype=int),
        }
    )
