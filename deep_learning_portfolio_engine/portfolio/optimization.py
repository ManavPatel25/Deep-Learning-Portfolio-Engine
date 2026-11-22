"""Long-only portfolio construction and risk-aware allocation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def optimize_portfolio_weights(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    method: str = "mean_variance",
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    top_k: int = 5,
) -> pd.Series:
    """Construct long-only weights using top-K, mean-variance, min-vol, or risk parity."""
    if not isinstance(expected_returns, pd.Series):
        raise TypeError("expected_returns must be a pandas Series")
    if not isinstance(covariance, pd.DataFrame):
        raise TypeError("covariance must be a pandas DataFrame")
    if expected_returns.empty:
        raise ValueError("expected_returns must not be empty")
    if expected_returns.index.has_duplicates or covariance.index.has_duplicates:
        raise ValueError("asset identifiers must be unique")
    if covariance.columns.has_duplicates:
        raise ValueError("covariance asset columns must be unique")
    assets = expected_returns.index
    if set(covariance.index) != set(assets) or set(covariance.columns) != set(assets):
        raise ValueError("covariance rows and columns must match expected_returns assets")

    expected = pd.to_numeric(expected_returns, errors="coerce").to_numpy(dtype=float)
    covariance = covariance.reindex(index=assets, columns=assets)
    covariance_values = covariance.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(expected).all():
        raise ValueError("expected_returns must contain only finite values")
    if not np.isfinite(covariance_values).all():
        raise ValueError("covariance must contain only finite values")
    if not np.allclose(covariance_values, covariance_values.T, rtol=1e-8, atol=1e-10):
        raise ValueError("covariance must be symmetric")
    covariance_values = (covariance_values + covariance_values.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(covariance_values)
    if eigenvalues.min() < -1e-8:
        raise ValueError("covariance must be positive semidefinite")
    if eigenvalues.min() < 0:
        covariance_values += np.eye(len(assets)) * (-eigenvalues.min() + 1e-12)
    if np.trace(covariance_values) <= 0:
        raise ValueError("covariance must contain positive variance")

    if not np.isfinite(min_weight) or not np.isfinite(max_weight):
        raise ValueError("weight bounds must be finite")
    if min_weight < 0 or max_weight > 1 or min_weight > max_weight:
        raise ValueError("weight bounds must satisfy 0 <= min_weight <= max_weight <= 1")
    asset_count = len(assets)
    if min_weight * asset_count > 1 or max_weight * asset_count < 1:
        raise ValueError("weight bounds cannot satisfy a fully invested portfolio")

    if method == "top_k":
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if min_weight != 0:
            raise ValueError("min_weight must be zero for top_k allocation")
        selected = expected_returns[expected_returns > 0].sort_values(
            ascending=False, kind="stable"
        ).head(top_k)
        if selected.empty:
            return pd.Series(0.0, index=assets, name="weight")
        equal_weight = 1.0 / len(selected)
        if equal_weight > max_weight:
            raise ValueError("max_weight is too small for an equal-weight top-K portfolio")
        weights = pd.Series(0.0, index=assets, name="weight")
        weights.loc[selected.index] = equal_weight
        return weights

    if method == "risk_parity":
        from scipy.optimize import minimize

        def risk_budget_error(weights: np.ndarray) -> float:
            variance = float(weights @ covariance_values @ weights)
            if variance <= 0:
                return float("inf")
            contributions = weights * (covariance_values @ weights) / variance
            return float(np.square(contributions - 1.0 / asset_count).sum())

        result = minimize(
            risk_budget_error,
            np.full(asset_count, 1.0 / asset_count),
            method="SLSQP",
            bounds=[(min_weight, max_weight)] * asset_count,
            constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(f"Risk-parity optimization failed: {result.message}")
        return pd.Series(result.x, index=assets, name="weight")

    if method not in {"mean_variance", "minimum_volatility"}:
        raise ValueError(
            "method must be 'top_k', 'mean_variance', 'minimum_volatility', or 'risk_parity'"
        )
    if method == "mean_variance" and (
        not np.isfinite(risk_aversion) or risk_aversion <= 0
    ):
        raise ValueError("risk_aversion must be finite and positive")

    try:
        import cvxpy as cp
    except ModuleNotFoundError as exc:
        raise ImportError("CVXPY is required for constrained portfolio optimization") from exc

    weights = cp.Variable(asset_count)
    risk = cp.quad_form(weights, cp.psd_wrap(covariance_values))
    constraints = [
        cp.sum(weights) == 1,
        weights >= min_weight,
        weights <= max_weight,
    ]
    if method == "mean_variance":
        objective = cp.Maximize(expected @ weights - risk_aversion * risk / 2.0)
    else:
        objective = cp.Minimize(risk)
    problem = cp.Problem(objective, constraints)
    problem.solve()
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"Portfolio optimization failed with status {problem.status!r}")

    return pd.Series(np.asarray(weights.value).reshape(-1), index=assets, name="weight")


def calculate_portfolio_statistics(
    weights: pd.Series,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
) -> dict[str, float]:
    """Calculate portfolio statistics from consistently annualized inputs."""
    if not isinstance(weights, pd.Series):
        raise TypeError("weights must be a pandas Series")
    if not isinstance(expected_returns, pd.Series):
        raise TypeError("expected_returns must be a pandas Series")
    if not isinstance(covariance, pd.DataFrame):
        raise TypeError("covariance must be a pandas DataFrame")
    if not weights.index.equals(expected_returns.index):
        raise ValueError("weights and expected_returns must have the same asset order")
    covariance = covariance.reindex(index=weights.index, columns=weights.index)
    weight_values = weights.to_numpy(dtype=float)
    expected = expected_returns.to_numpy(dtype=float)
    covariance_values = covariance.to_numpy(dtype=float)
    if not (
        np.isfinite(weight_values).all()
        and np.isfinite(expected).all()
        and np.isfinite(covariance_values).all()
    ):
        raise ValueError("weights, expected_returns, and covariance must be finite")
    expected_return = float(weight_values @ expected)
    variance = float(weight_values @ covariance_values @ weight_values)
    if variance < -1e-10:
        raise ValueError("portfolio variance must not be negative")
    annualized_volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe_ratio = (
        float(expected_return / annualized_volatility)
        if annualized_volatility > 0
        else float("nan")
    )
    return {
        "expected_return": expected_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
    }


def estimate_annualized_moments(
    asset_returns: pd.DataFrame,
    periods_per_year: int = 252,
) -> tuple[pd.Series, pd.DataFrame]:
    """Estimate annualized expected returns and covariance from daily asset returns."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("asset_returns must be a pandas DataFrame")
    if asset_returns.empty:
        raise ValueError("asset_returns must not be empty")
    if asset_returns.shape[0] < 2:
        raise ValueError("at least two return observations are required")
    if asset_returns.columns.has_duplicates:
        raise ValueError("asset identifiers must be unique")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    returns = asset_returns.apply(pd.to_numeric, errors="coerce").astype(float)
    if returns.isna().any().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("asset_returns must contain only finite numeric values")
    expected_returns = returns.mean() * periods_per_year
    covariance = returns.cov() * periods_per_year
    return expected_returns, covariance
