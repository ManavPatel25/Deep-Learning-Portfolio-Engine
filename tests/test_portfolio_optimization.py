import numpy as np
import pandas as pd
import pytest

from deep_learning_portfolio_engine.portfolio import (
    calculate_portfolio_statistics,
    estimate_annualized_moments,
    optimize_portfolio_weights,
)


@pytest.fixture
def portfolio_inputs():
    assets = ["AAA", "BBB", "CCC"]
    expected_returns = pd.Series([0.12, 0.08, 0.05], index=assets)
    covariance = pd.DataFrame(
        np.diag([0.01, 0.04, 0.09]),
        index=assets,
        columns=assets,
    )
    return expected_returns, covariance


def test_top_k_weights_select_positive_forecasts(portfolio_inputs):
    expected, covariance = portfolio_inputs

    weights = optimize_portfolio_weights(
        expected, covariance, method="top_k", top_k=2
    )

    assert weights.to_dict() == {"AAA": 0.5, "BBB": 0.5, "CCC": 0.0}
    assert weights.sum() == pytest.approx(1.0)


def test_minimum_volatility_respects_allocation_constraints(portfolio_inputs):
    expected, covariance = portfolio_inputs

    weights = optimize_portfolio_weights(
        expected,
        covariance,
        method="minimum_volatility",
        max_weight=0.6,
    )

    assert weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert weights.max() <= 0.6 + 1e-5
    assert weights["AAA"] > weights["CCC"]


def test_mean_variance_and_risk_parity_return_valid_weights(portfolio_inputs):
    expected, covariance = portfolio_inputs

    mean_variance = optimize_portfolio_weights(
        expected, covariance, method="mean_variance", risk_aversion=2.0
    )
    risk_parity = optimize_portfolio_weights(
        expected, covariance, method="risk_parity"
    )

    assert mean_variance.sum() == pytest.approx(1.0, abs=1e-5)
    assert risk_parity.sum() == pytest.approx(1.0, abs=1e-5)
    assert risk_parity.min() >= 0
    stats = calculate_portfolio_statistics(mean_variance, expected, covariance)
    assert stats["annualized_volatility"] > 0
    assert np.isfinite(stats["sharpe_ratio"])


def test_optimizer_rejects_mismatched_assets(portfolio_inputs):
    expected, covariance = portfolio_inputs
    covariance = covariance.rename(columns={"CCC": "OTHER"})

    with pytest.raises(ValueError, match="must match"):
        optimize_portfolio_weights(expected, covariance)


def test_annualized_moments_use_daily_return_observations():
    returns = pd.DataFrame(
        {
            "AAA": [0.01, -0.01, 0.02],
            "BBB": [0.00, 0.01, -0.01],
        }
    )

    expected, covariance = estimate_annualized_moments(returns, periods_per_year=252)

    pd.testing.assert_series_equal(expected, returns.mean() * 252)
    pd.testing.assert_frame_equal(covariance, returns.cov() * 252)
