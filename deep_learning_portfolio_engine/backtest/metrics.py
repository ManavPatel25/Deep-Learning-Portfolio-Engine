"""Portfolio performance and risk metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_performance_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """Calculate annualized performance and historical downside-risk statistics."""
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    if returns.empty:
        raise ValueError("returns must not be empty")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if not np.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    returns = pd.to_numeric(returns, errors="coerce").astype(float)
    if returns.isna().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("returns must contain only finite numeric values")
    if returns.le(-1).any():
        raise ValueError("returns must be greater than -1")

    daily_risk_free_rate = risk_free_rate / periods_per_year
    excess_returns = returns - daily_risk_free_rate
    standard_deviation = float(excess_returns.std(ddof=1))
    sharpe_ratio = (
        float(np.sqrt(periods_per_year) * excess_returns.mean() / standard_deviation)
        if standard_deviation > 0
        else float("nan")
    )

    downside = np.minimum(excess_returns.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    sortino_ratio = (
        float(np.sqrt(periods_per_year) * excess_returns.mean() / downside_deviation)
        if downside_deviation > 0
        else float("nan")
    )

    compounded_returns = np.cumprod(1.0 + returns.to_numpy())
    total_return = float(compounded_returns[-1] - 1.0)
    annualized_return = float(
        np.expm1(np.log1p(returns.to_numpy()).sum() * periods_per_year / len(returns))
    )
    running_peaks = np.maximum.accumulate(np.concatenate(([1.0], compounded_returns)))[1:]
    max_drawdown = float(np.min(compounded_returns / running_peaks - 1.0))
    tail_quantile = float(returns.quantile(1.0 - confidence_level))
    tail_returns = returns[returns <= tail_quantile]

    metrics = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(periods_per_year)),
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown": max_drawdown,
        "historical_var": -tail_quantile,
        "historical_cvar": float(-tail_returns.mean()),
        "win_rate": float(returns.gt(0).mean()),
    }

    if benchmark_returns is not None:
        if not isinstance(benchmark_returns, pd.Series):
            raise TypeError("benchmark_returns must be a pandas Series")
        if not returns.index.equals(benchmark_returns.index):
            raise ValueError("benchmark_returns must have the same index as returns")
        benchmark_returns = pd.to_numeric(benchmark_returns, errors="coerce").astype(float)
        if (
            benchmark_returns.isna().any()
            or not np.isfinite(benchmark_returns.to_numpy()).all()
            or benchmark_returns.le(-1).any()
        ):
            raise ValueError("benchmark_returns must contain finite values greater than -1")
        benchmark_excess = benchmark_returns - daily_risk_free_rate
        benchmark_variance = float(benchmark_excess.var(ddof=1))
        if benchmark_variance > 0:
            beta = float(excess_returns.cov(benchmark_excess) / benchmark_variance)
            alpha = float(
                (excess_returns.mean() - beta * benchmark_excess.mean()) * periods_per_year
            )
        else:
            beta = float("nan")
            alpha = float("nan")
        metrics["benchmark_beta"] = beta
        metrics["annualized_alpha"] = alpha

    return metrics
