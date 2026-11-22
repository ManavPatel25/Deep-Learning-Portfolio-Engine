import numpy as np
import pandas as pd
import pytest

from deep_learning_portfolio_engine.models import (
    predict_latest_deep,
    run_deep_learning_tournament,
)


def _sample_training_data():
    rng = np.random.default_rng(42)
    rows = []
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    for date in pd.date_range("2020-01-01", periods=60, freq="D"):
        features = rng.normal(size=len(tickers))
        noise = rng.normal(scale=0.001, size=len(tickers))
        for ticker, feature, error in zip(tickers, features, noise):
            rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "signal_feature": feature,
                    "other_feature": rng.normal(),
                    "volume_feature": int(rng.integers(100, 1000)),
                    "target_1d": 0.004 * feature + error,
                }
            )
    return pd.DataFrame(rows)


def test_deep_tournament_compares_three_with_chronological_test():
    pytest.importorskip("torch")
    data = _sample_training_data()
    latest_date = data["date"].max()
    data.loc[data["date"].eq(latest_date), "target_1d"] = np.nan
    data.loc[
        data.index[data["date"].eq(latest_date) & data["ticker"].eq("AAA")][0],
        "signal_feature",
    ] = np.nan
    result = run_deep_learning_tournament(
        data,
        sequence_length=5,
        top_k=2,
        transaction_cost_bps=0,
        epochs=2,
        batch_size=64,
        hidden_size=8,
        random_state=7,
    )

    assert set(result.leaderboard["model"]) == {"lstm", "gru", "tcn"}
    assert result.winner == result.leaderboard.iloc[0]["model"]
    assert result.validation_predictions["date"].max() < result.test_predictions["date"].min()
    assert {"rmse", "mae", "net_sharpe_ratio"} <= set(result.test_metrics)

    forecasts = predict_latest_deep(data, result)

    assert set(forecasts["ticker"]) == {"AAA", "BBB", "CCC", "DDD"}
    assert forecasts["date"].eq(latest_date).all()
    assert np.isfinite(forecasts["signal"]).all()
    assert forecasts.loc[forecasts["ticker"].eq("AAA"), "imputed_feature_count"].item() == 1
    assert forecasts.loc[forecasts["ticker"].ne("AAA"), "imputed_feature_count"].eq(0).all()


def test_walk_forward_tournament_supports_transformer_candidate():
    pytest.importorskip("torch")
    result = run_deep_learning_tournament(
        _sample_training_data(),
        sequence_length=5,
        top_k=2,
        transaction_cost_bps=0,
        epochs=1,
        batch_size=64,
        hidden_size=8,
        random_state=11,
        candidate_models=("lstm", "gru", "transformer"),
        validation_folds=2,
    )

    assert set(result.leaderboard["model"]) == {"lstm", "gru", "transformer"}
    assert result.validation_predictions["date"].max() < result.test_predictions["date"].min()
