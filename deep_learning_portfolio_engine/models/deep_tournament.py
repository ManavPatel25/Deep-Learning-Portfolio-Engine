"""Chronological LSTM, GRU, and TCN model comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from deep_learning_portfolio_engine.backtest import (
    calculate_performance_metrics,
    run_backtest,
)


@dataclass
class DeepLearningTournamentResult:
    """Validation champion and its untouched final-test evaluation."""

    winner: str
    leaderboard: pd.DataFrame
    validation_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    test_metrics: dict[str, float]
    model: Any
    feature_columns: tuple[str, ...]
    sequence_length: int
    hidden_size: int
    epochs: int
    batch_size: int
    learning_rate: float
    random_state: int


def _build_sequences(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    target_column: str,
    sequence_length: int,
    selected_dates: set[pd.Timestamp],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sequences: list[np.ndarray] = []
    targets: list[float] = []
    metadata: list[dict[str, Any]] = []
    for ticker, group in frame.groupby("ticker", sort=False):
        group = group.sort_values("date")
        values = group.loc[:, feature_columns].to_numpy(dtype=np.float32)
        ticker_targets = group[target_column].to_numpy(dtype=np.float32)
        dates = group["date"].to_numpy()
        for index in range(sequence_length - 1, len(group)):
            date = pd.Timestamp(dates[index])
            if date not in selected_dates:
                continue
            sequences.append(values[index - sequence_length + 1 : index + 1])
            targets.append(float(ticker_targets[index]))
            metadata.append({"date": date, "ticker": ticker})
    if not sequences:
        raise ValueError("No complete input sequences are available for this date partition")
    return (
        np.stack(sequences),
        np.asarray(targets, dtype=np.float32),
        pd.DataFrame(metadata),
    )


def _make_network(
    torch: Any,
    model_name: str,
    feature_count: int,
    hidden_size: int,
    sequence_length: int,
) -> Any:
    nn = torch.nn

    if model_name in {"lstm", "gru"}:
        recurrent_type = nn.LSTM if model_name == "lstm" else nn.GRU

        class RecurrentForecaster(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.recurrent = recurrent_type(
                    input_size=feature_count,
                    hidden_size=hidden_size,
                    batch_first=True,
                )
                self.output = nn.Linear(hidden_size, 1)

            def forward(self, values: Any) -> Any:
                encoded, _ = self.recurrent(values)
                return self.output(encoded[:, -1, :]).squeeze(-1)

        return RecurrentForecaster()

    if model_name == "transformer":
        class TransformerForecaster(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.projection = nn.Linear(feature_count, hidden_size)
                self.position = nn.Parameter(torch.zeros(1, sequence_length, hidden_size))
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=4,
                    dim_feedforward=hidden_size * 2,
                    dropout=0.1,
                    batch_first=True,
                    activation="gelu",
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
                self.output = nn.Linear(hidden_size, 1)

            def forward(self, values: Any) -> Any:
                encoded = self.projection(values) + self.position[:, : values.shape[1], :]
                encoded = self.encoder(encoded)
                return self.output(encoded[:, -1, :]).squeeze(-1)

        return TransformerForecaster()

    class TemporalConvForecaster(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(feature_count, hidden_size, kernel_size=3, padding=2)
            self.conv2 = nn.Conv1d(
                hidden_size,
                hidden_size,
                kernel_size=3,
                dilation=2,
                padding=4,
            )
            self.output = nn.Linear(hidden_size, 1)

        def forward(self, values: Any) -> Any:
            sequence_length = values.shape[1]
            encoded = values.transpose(1, 2)
            encoded = torch.nn.functional.gelu(self.conv1(encoded)[:, :, :sequence_length])
            encoded = torch.nn.functional.gelu(self.conv2(encoded)[:, :, :sequence_length])
            return self.output(encoded[:, :, -1]).squeeze(-1)

    return TemporalConvForecaster()


def _fit_network(
    torch: Any,
    model: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    random_state: int,
) -> Any:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_function = torch.nn.SmoothL1Loss()
    generator = np.random.default_rng(random_state)
    model.train()
    for _ in range(epochs):
        order = generator.permutation(len(inputs))
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch_inputs = torch.from_numpy(inputs[indices])
            batch_targets = torch.from_numpy(targets[indices])
            optimizer.zero_grad()
            loss = loss_function(model(batch_inputs), batch_targets)
            loss.backward()
            optimizer.step()
    return model


def _evaluate_network(
    torch: Any,
    model: Any,
    inputs: np.ndarray,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(inputs)).cpu().numpy()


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


def _scale_features(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    training_dates: set[pd.Timestamp],
) -> pd.DataFrame:
    training_rows = frame.loc[frame["date"].isin(training_dates)]
    feature_mean = training_rows.loc[:, feature_columns].mean()
    feature_scale = training_rows.loc[:, feature_columns].std(ddof=0).replace(0, 1.0)
    scaled = frame.copy()
    for column in feature_columns:
        scaled[column] = (scaled[column] - feature_mean[column]) / feature_scale[column]
    return scaled


def run_deep_learning_tournament(
    data: pd.DataFrame,
    target_column: str = "target_1d",
    sequence_length: int = 20,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    top_k: int = 5,
    transaction_cost_bps: float = 10.0,
    epochs: int = 20,
    batch_size: int = 64,
    hidden_size: int = 32,
    learning_rate: float = 0.001,
    random_state: int = 42,
    candidate_models: tuple[str, ...] = ("lstm", "gru", "tcn"),
    validation_folds: int = 1,
) -> DeepLearningTournamentResult:
    """Compare three sequence models and choose by out-of-sample net Sharpe.

    Set validation_folds above one for expanding-window walk-forward model
    selection. The final chronological test window remains untouched.
    """
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PyTorch is required for the deep-learning tournament; install requirements.txt"
        ) from exc

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("data must not be empty")
    if sequence_length <= 0 or epochs <= 0 or batch_size <= 0 or hidden_size <= 0:
        raise ValueError("sequence_length, epochs, batch_size, and hidden_size must be positive")
    if not isinstance(validation_folds, int) or isinstance(validation_folds, bool) or validation_folds <= 0:
        raise ValueError("validation_folds must be a positive integer")
    if len(candidate_models) != 3 or len(set(candidate_models)) != 3:
        raise ValueError("candidate_models must contain exactly three distinct model names")
    if not set(candidate_models).issubset({"lstm", "gru", "tcn", "transformer"}):
        raise ValueError("candidate_models may contain only lstm, gru, tcn, and transformer")
    if "transformer" in candidate_models and hidden_size % 4:
        raise ValueError("hidden_size must be divisible by 4 when using the transformer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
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
    test_start = int(len(unique_dates) * (1 - test_fraction))
    if test_start <= 2 or test_start >= len(unique_dates):
        raise ValueError("Date fractions must leave non-empty development and test periods")
    development_dates = unique_dates[:test_start]
    test_dates = set(unique_dates[test_start:])
    if validation_folds == 1:
        train_end = int(len(unique_dates) * (1 - validation_fraction - test_fraction))
        if train_end < 2 or train_end >= test_start:
            raise ValueError("Date fractions must leave non-empty train, validation, and test periods")
        validation_splits = [
            (set(development_dates[:train_end]), set(development_dates[train_end:]))
        ]
    else:
        initial_train_end = len(development_dates) // 2
        fold_width = (len(development_dates) - initial_train_end) // validation_folds
        if initial_train_end < 2 or fold_width < 1:
            raise ValueError("Not enough dates for the requested walk-forward folds")
        validation_splits = []
        for fold in range(validation_folds):
            validation_start = initial_train_end + fold * fold_width
            validation_end = (
                len(development_dates)
                if fold == validation_folds - 1
                else initial_train_end + (fold + 1) * fold_width
            )
            validation_splits.append(
                (
                    set(development_dates[:validation_start]),
                    set(development_dates[validation_start:validation_end]),
                )
            )

    model_names = tuple(candidate_models)
    leaderboard_rows: list[dict[str, float | str]] = []
    validation_predictions: dict[str, pd.DataFrame] = {}
    for offset, name in enumerate(model_names):
        fold_predictions = []
        for fold, (train_dates, validation_dates) in enumerate(validation_splits):
            scaled = _scale_features(frame, feature_columns, train_dates)
            train_x, train_y, _ = _build_sequences(
                scaled, feature_columns, target_column, sequence_length, train_dates
            )
            validation_x, validation_y, validation_meta = _build_sequences(
                scaled, feature_columns, target_column, sequence_length, validation_dates
            )
            torch.manual_seed(random_state + offset + fold)
            model = _make_network(
                torch, name, len(feature_columns), hidden_size, sequence_length
            )
            _fit_network(
                torch,
                model,
                train_x,
                train_y,
                epochs,
                batch_size,
                learning_rate,
                random_state + offset + fold,
            )
            predicted = _evaluate_network(torch, model, validation_x)
            prediction_frame = validation_meta.copy()
            prediction_frame["signal"] = predicted
            prediction_frame["asset_return"] = validation_y
            fold_predictions.append(prediction_frame)

        combined_validation_predictions = pd.concat(fold_predictions, ignore_index=True)
        portfolio_metrics = _evaluate_predictions(
            combined_validation_predictions, top_k, transaction_cost_bps
        )
        validation_predictions[name] = combined_validation_predictions
        validation_actual = combined_validation_predictions["asset_return"].to_numpy()
        validation_signal = combined_validation_predictions["signal"].to_numpy()
        leaderboard_rows.append(
            {
                "model": name,
                "validation_net_sharpe": portfolio_metrics["sharpe_ratio"],
                "validation_net_return": portfolio_metrics["total_return"],
                "validation_rmse": float(
                    np.sqrt(np.mean(np.square(validation_signal - validation_actual)))
                ),
                "validation_mae": float(
                    np.mean(np.abs(validation_signal - validation_actual))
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

    scaled = _scale_features(frame, feature_columns, set(development_dates))
    combined_x, combined_y, _ = _build_sequences(
        scaled,
        feature_columns,
        target_column,
        sequence_length,
        set(development_dates),
    )
    test_x, test_y, test_meta = _build_sequences(
        scaled, feature_columns, target_column, sequence_length, test_dates
    )
    final_model = _make_network(
        torch, winner, len(feature_columns), hidden_size, sequence_length
    )
    _fit_network(
        torch,
        final_model,
        combined_x,
        combined_y,
        epochs,
        batch_size,
        learning_rate,
        random_state,
    )
    test_signal = _evaluate_network(torch, final_model, test_x)
    test_predictions = test_meta.copy()
    test_predictions["signal"] = test_signal
    test_predictions["asset_return"] = test_y
    test_portfolio_metrics = _evaluate_predictions(
        test_predictions, top_k, transaction_cost_bps
    )
    test_metrics = {
        "rmse": float(np.sqrt(np.mean(np.square(test_signal - test_y)))),
        "mae": float(np.mean(np.abs(test_signal - test_y))),
        **{
            f"net_{name}": value
            for name, value in test_portfolio_metrics.items()
        },
    }

    return DeepLearningTournamentResult(
        winner=winner,
        leaderboard=leaderboard,
        validation_predictions=validation_predictions[winner],
        test_predictions=test_predictions,
        test_metrics=test_metrics,
        model=final_model,
        feature_columns=feature_columns,
        sequence_length=sequence_length,
        hidden_size=hidden_size,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        random_state=random_state,
    )


def predict_latest_deep(
    data: pd.DataFrame,
    result: DeepLearningTournamentResult,
    target_column: str = "target_1d",
) -> pd.DataFrame:
    """Refit the selected sequence model on all labeled history and forecast latest rows."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PyTorch is required for next-session deep-learning forecasts"
        ) from exc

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

    features = frame.loc[:, result.feature_columns].replace([np.inf, -np.inf], np.nan)
    frame.loc[:, result.feature_columns] = features
    feature_is_finite = np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
    target_is_finite = np.isfinite(frame[target_column].fillna(0).to_numpy(dtype=float))
    labeled_mask = frame[target_column].notna() & feature_is_finite & target_is_finite
    training_rows = frame.loc[labeled_mask].sort_values(["date", "ticker"])
    if training_rows.empty:
        raise ValueError("No labeled rows are available to refit the selected model")

    latest_date = frame["date"].max()
    latest = frame.loc[frame["date"].eq(latest_date)]
    expected_tickers = set(frame["ticker"].dropna().unique())
    if set(latest["ticker"].unique()) != expected_tickers:
        raise ValueError("Latest market session is missing one or more ticker rows")

    training_dates = set(training_rows["date"].unique())
    feature_medians = training_rows.loc[:, result.feature_columns].median()
    if not np.isfinite(feature_medians.to_numpy(dtype=float)).all():
        raise ValueError("Selected model features have no finite labeled values for imputation")
    latest_features = latest.loc[:, result.feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    imputed_feature_count = latest_features.isna().sum(axis=1)
    latest_features = latest_features.fillna(feature_medians)
    if not np.isfinite(latest_features.to_numpy(dtype=float)).all():
        raise ValueError("Latest model features remain non-finite after labeled-history imputation")

    feature_mean = training_rows.loc[:, result.feature_columns].mean()
    feature_scale = training_rows.loc[:, result.feature_columns].std(ddof=0).replace(0, 1.0)
    scaled = frame.copy().sort_values(["date", "ticker"])
    scaled.loc[:, result.feature_columns] = scaled.loc[
        :, result.feature_columns
    ].fillna(feature_medians)
    for column in result.feature_columns:
        scaled[column] = (scaled[column] - feature_mean[column]) / feature_scale[column]
    scaled_training = scaled.loc[training_rows.index]
    train_x, train_y, _ = _build_sequences(
        scaled_training,
        result.feature_columns,
        target_column,
        result.sequence_length,
        training_dates,
    )

    latest_sequences = []
    latest_tickers = []
    for ticker in sorted(expected_tickers):
        history = scaled.loc[
            scaled["ticker"].eq(ticker) & scaled["date"].le(latest_date)
        ].sort_values("date")
        window = history.loc[:, result.feature_columns].tail(result.sequence_length)
        if len(window) != result.sequence_length:
            raise ValueError(
                f"Ticker {ticker} has fewer than {result.sequence_length} valid feature rows"
            )
        latest_sequences.append(window.to_numpy(dtype=np.float32))
        latest_tickers.append(ticker)

    torch.manual_seed(result.random_state)
    model = _make_network(
        torch,
        result.winner,
        len(result.feature_columns),
        result.hidden_size,
        result.sequence_length,
    )
    _fit_network(
        torch,
        model,
        train_x,
        train_y,
        result.epochs,
        result.batch_size,
        result.learning_rate,
        result.random_state,
    )
    predictions = _evaluate_network(
        torch,
        model,
        np.stack(latest_sequences),
    )
    imputed_counts_by_ticker = dict(
        zip(latest["ticker"], imputed_feature_count.to_numpy(dtype=int))
    )
    return pd.DataFrame(
        {
            "date": latest_date,
            "ticker": latest_tickers,
            "signal": predictions,
            "imputed_feature_count": [
                imputed_counts_by_ticker[ticker] for ticker in latest_tickers
            ],
        }
    )
