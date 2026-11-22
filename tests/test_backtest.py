import numpy as np
import pandas as pd
import pytest

from deep_learning_portfolio_engine.backtest import (
    calculate_performance_metrics,
    run_backtest,
)


def test_backtest_selects_top_positive_signals_and_charges_turnover():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
            ),
            "ticker": ["AAA", "BBB"] * 3,
            "signal": [0.2, 0.1, 0.0, 0.3, -0.1, -0.2],
            "asset_return": [0.02, 0.03, 0.05, 0.04, 0.01, 0.02],
        }
    )

    result = run_backtest(data, top_k=1, transaction_cost_bps=10)

    np.testing.assert_allclose(result["gross_return"], [0.02, 0.04, 0.0])
    np.testing.assert_allclose(result["turnover"], [1.0, 2.0, 1.0])
    np.testing.assert_allclose(result["transaction_cost"], [0.001, 0.002, 0.001])
    np.testing.assert_allclose(result["net_return"], [0.019, 0.038, -0.001])
    assert result["positions"].tolist() == [1, 1, 0]


def test_backtest_rejects_duplicate_ticker_dates():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "ticker": ["AAA", "AAA"],
            "signal": [0.1, 0.2],
            "asset_return": [0.01, 0.02],
        }
    )

    with pytest.raises(ValueError, match="one row per date and ticker"):
        run_backtest(data)


def test_backtest_rejects_non_finite_model_inputs():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"]),
            "ticker": ["AAA"],
            "signal": [np.nan],
            "asset_return": [0.01],
        }
    )

    with pytest.raises(ValueError, match="finite numeric"):
        run_backtest(data)


def test_backtest_accepts_optimizer_weights():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "ticker": ["AAA", "BBB"] * 2,
            "signal": [0.2, 0.1, 0.2, 0.1],
            "asset_return": [0.02, 0.04, 0.01, 0.03],
            "weight": [0.75, 0.25, 0.5, 0.5],
        }
    )

    result = run_backtest(data, transaction_cost_bps=0, weight_column="weight")

    np.testing.assert_allclose(result["gross_return"], [0.025, 0.02])
    np.testing.assert_allclose(result["turnover"], [1.0, 0.5])


def test_backtest_rejects_leveraged_optimizer_weights():
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "ticker": ["AAA", "BBB"],
            "signal": [0.2, 0.1],
            "asset_return": [0.02, 0.04],
            "weight": [0.75, 0.5],
        }
    )

    with pytest.raises(ValueError, match="sum to at most one"):
        run_backtest(data, weight_column="weight")


def test_performance_metrics_calculate_returns_and_drawdown():
    returns = pd.Series([0.1, -0.1], index=pd.date_range("2024-01-01", periods=2))

    metrics = calculate_performance_metrics(returns)

    assert metrics["total_return"] == pytest.approx(-0.01)
    assert metrics["max_drawdown"] == pytest.approx(-0.1)
    assert metrics["win_rate"] == pytest.approx(0.5)
    assert metrics["historical_var"] == pytest.approx(0.09)
    assert metrics["historical_cvar"] == pytest.approx(0.1)


def test_performance_metrics_calculate_beta_and_alpha():
    benchmark = pd.Series([0.01, -0.01, 0.02], index=pd.date_range("2024-01-01", periods=3))
    returns = benchmark * 2

    metrics = calculate_performance_metrics(returns, benchmark_returns=benchmark)

    assert metrics["benchmark_beta"] == pytest.approx(2.0)
    assert metrics["annualized_alpha"] == pytest.approx(0.0)


def test_performance_metrics_reject_misaligned_benchmark():
    returns = pd.Series([0.01, 0.02], index=[1, 2])
    benchmark = pd.Series([0.01, 0.02], index=[2, 3])

    with pytest.raises(ValueError, match="same index"):
        calculate_performance_metrics(returns, benchmark_returns=benchmark)
