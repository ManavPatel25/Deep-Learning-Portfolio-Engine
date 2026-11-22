"""Leak-aware daily long-only signal backtesting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(
    data: pd.DataFrame,
    signal_column: str = "signal",
    return_column: str = "asset_return",
    top_k: int = 5,
    transaction_cost_bps: float = 10.0,
    weight_column: str | None = None,
) -> pd.DataFrame:
    """Backtest top-K forecasts or supplied long-only weights against forward returns.

    Each row's signal is assumed to be available at that row's date and its
    return column to contain the subsequent period's realized asset return.
    When weight_column is set, its per-date weights must sum to at most one;
    any remainder is held as cash.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    required = {"date", "ticker", signal_column, return_column}
    if weight_column is not None:
        required.add(weight_column)
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if data.empty:
        raise ValueError("data must not be empty")
    if weight_column is None and (
        not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer")
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps must be finite and non-negative")

    columns = ["date", "ticker", signal_column, return_column]
    if weight_column is not None:
        columns.append(weight_column)
    frame = data.loc[:, columns].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    if frame["date"].isna().any():
        raise ValueError("date must contain valid timestamps")
    frame["date"] = frame["date"].dt.tz_localize(None)
    frame["ticker"] = frame["ticker"].astype("string").str.strip().str.upper()
    if frame["ticker"].isna().any() or frame["ticker"].eq("").any():
        raise ValueError("ticker values must not be empty")
    frame[signal_column] = pd.to_numeric(frame[signal_column], errors="coerce")
    frame[return_column] = pd.to_numeric(frame[return_column], errors="coerce")
    numeric_columns = [signal_column, return_column]
    if weight_column is not None:
        frame[weight_column] = pd.to_numeric(frame[weight_column], errors="coerce")
        numeric_columns.append(weight_column)
    numeric = frame[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("signals and returns must contain only finite numeric values")
    if frame[return_column].le(-1).any():
        raise ValueError("asset returns must be greater than -1")
    if frame.duplicated(["date", "ticker"]).any():
        raise ValueError("data must contain at most one row per date and ticker")

    frame = frame.sort_values(["date", "ticker"]).reset_index(drop=True)
    if weight_column is None:
        frame["rank"] = frame.groupby("date", sort=False)[signal_column].rank(
            method="first", ascending=False
        )
        frame["selected"] = frame["rank"].le(top_k) & frame[signal_column].gt(0)
        selected_count = frame.groupby("date", sort=False)["selected"].transform("sum")
        frame["weight"] = np.where(frame["selected"], 1.0 / selected_count.clip(lower=1), 0.0)
    else:
        if frame[weight_column].lt(0).any() or frame[weight_column].gt(1).any():
            raise ValueError("portfolio weights must be between zero and one")
        total_weight = frame.groupby("date", sort=False)[weight_column].sum()
        if total_weight.gt(1.0 + 1e-8).any():
            raise ValueError("portfolio weights must sum to at most one on each date")
        frame["weight"] = frame[weight_column]
        frame["selected"] = frame["weight"].gt(0)

    weights = frame.pivot(index="date", columns="ticker", values="weight").fillna(0.0)
    asset_returns = frame.pivot(index="date", columns="ticker", values=return_column)
    asset_returns = asset_returns.reindex(index=weights.index, columns=weights.columns)

    daily = pd.DataFrame(index=weights.index)
    daily["gross_return"] = (weights * asset_returns.fillna(0.0)).sum(axis=1)
    daily["turnover"] = (weights - weights.shift(1, fill_value=0.0)).abs().sum(axis=1)
    daily["transaction_cost"] = daily["turnover"] * transaction_cost_bps / 10_000.0
    daily["net_return"] = daily["gross_return"] - daily["transaction_cost"]
    daily["positions"] = frame.groupby("date", sort=True)["selected"].sum().astype(int)
    daily.index.name = "date"
    return daily.reset_index()
