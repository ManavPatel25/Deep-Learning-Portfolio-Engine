import numpy as np
import pandas as pd
import pytest

from deep_learning_portfolio_engine.models import (
    predict_latest_classical,
    run_classical_model_tournament,
)


def _sample_training_data():
    rng = np.random.default_rng(42)
    rows = []
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    for date in pd.date_range("2020-01-01", periods=80, freq="D"):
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


def test_classical_tournament_compares_three_and_holds_out_test_dates():
    result = run_classical_model_tournament(
        _sample_training_data(),
        top_k=2,
        transaction_cost_bps=0,
        random_state=7,
    )

    assert set(result.leaderboard["model"]) == {
        "random_forest",
        "gradient_boosting",
        "hist_gradient_boosting",
    }
    assert result.winner == result.leaderboard.iloc[0]["model"]
    assert result.validation_predictions["date"].max() < result.test_predictions["date"].min()
    assert {"rmse", "mae", "net_sharpe_ratio"} <= set(result.test_metrics)
    assert result.feature_columns == ("signal_feature", "other_feature", "volume_feature")


def test_classical_champion_refits_and_predicts_latest_rows():
    data = _sample_training_data()
    latest_date = data["date"].max()
    data.loc[data["date"].eq(latest_date), "target_1d"] = np.nan
    data.loc[data.index[data["date"].eq(latest_date)][0], "signal_feature"] = np.nan
    result = run_classical_model_tournament(
        data,
        top_k=2,
        transaction_cost_bps=0,
        random_state=7,
    )

    forecasts = predict_latest_classical(data, result)

    assert set(forecasts["ticker"]) == {"AAA", "BBB", "CCC", "DDD"}
    assert forecasts["date"].eq(latest_date).all()
    assert np.isfinite(forecasts["signal"]).all()
    assert forecasts.loc[forecasts["ticker"].eq("AAA"), "imputed_feature_count"].item() == 1
    assert forecasts.loc[forecasts["ticker"].ne("AAA"), "imputed_feature_count"].eq(0).all()


def test_classical_tournament_requires_enough_dates():
    data = _sample_training_data().iloc[:8].copy()

    with pytest.raises(ValueError, match="five distinct dates"):
        run_classical_model_tournament(data)


def test_classical_tournament_rejects_target_as_only_numeric_column():
    data = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10),
            "ticker": ["AAA"] * 10,
            "target_1d": np.linspace(-0.01, 0.01, 10),
        }
    )

    with pytest.raises(ValueError, match="numeric feature"):
        run_classical_model_tournament(data)
