"""Persistent long-only paper portfolio with next-session-open execution."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PaperPortfolioState:
    """Current paper-account values and its persisted activity tables."""

    as_of: pd.Timestamp
    initial_capital: float
    cash: float
    holdings_value: float
    equity: float
    total_return: float
    pending_rebalance: bool
    pending_signal_date: str | None
    target_weights: pd.DataFrame
    holdings: pd.DataFrame
    trades: pd.DataFrame
    snapshots: pd.DataFrame


def paper_account_path(
    tickers: Sequence[str],
    base_directory: str | Path = Path("data") / "processed",
) -> Path:
    """Return a stable, ticker-universe-specific local account path."""
    normalized = sorted({str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()})
    if not normalized:
        raise ValueError("tickers must contain at least one ticker symbol")
    key = hashlib.sha256(",".join(normalized).encode("utf-8")).hexdigest()[:12]
    return Path(base_directory) / f"paper_portfolio_{key}.sqlite"


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS account (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            initial_capital REAL NOT NULL,
            cash REAL NOT NULL,
            tickers_json TEXT NOT NULL,
            last_rebalance_period TEXT
        );
        CREATE TABLE IF NOT EXISTS holdings (
            ticker TEXT PRIMARY KEY,
            shares REAL NOT NULL CHECK (shares >= 0)
        );
        CREATE TABLE IF NOT EXISTS pending_rebalances (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            signal_date TEXT NOT NULL,
            period_key TEXT NOT NULL,
            target_weights_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fill_date TEXT NOT NULL,
            ticker TEXT NOT NULL,
            side TEXT NOT NULL,
            shares REAL NOT NULL,
            price REAL NOT NULL,
            fee REAL NOT NULL,
            signal_date TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS snapshots (
            date TEXT PRIMARY KEY,
            cash REAL NOT NULL,
            holdings_value REAL NOT NULL,
            equity REAL NOT NULL,
            total_return REAL NOT NULL,
            pending_rebalance INTEGER NOT NULL
        );
        """
    )


def _target_weights(
    forecasts: pd.DataFrame,
    tickers: tuple[str, ...],
    top_k: int,
) -> dict[str, float]:
    weights = {ticker: 0.0 for ticker in tickers}
    selected = (
        forecasts.loc[forecasts["signal"].gt(0)]
        .sort_values(["signal", "ticker"], ascending=[False, True], kind="stable")
        .head(top_k)
    )
    if not selected.empty:
        equal_weight = 1.0 / len(selected)
        for ticker in selected["ticker"]:
            weights[str(ticker)] = equal_weight
    return weights


def _execute_pending_rebalance(
    connection: sqlite3.Connection,
    prices: pd.DataFrame,
    tickers: tuple[str, ...],
    transaction_cost_bps: float,
) -> None:
    pending = connection.execute(
        "SELECT signal_date, target_weights_json FROM pending_rebalances WHERE id = 1"
    ).fetchone()
    if pending is None:
        return

    signal_date = pd.Timestamp(pending["signal_date"])
    future_prices = prices.loc[prices["date"].gt(signal_date)]
    open_prices = future_prices.pivot(index="date", columns="ticker", values="open")
    open_prices = open_prices.reindex(columns=tickers).dropna(subset=list(tickers))
    if open_prices.empty:
        return

    fill_date = open_prices.index.min()
    fill_values = open_prices.loc[fill_date]
    cash = float(
        connection.execute("SELECT cash FROM account WHERE id = 1").fetchone()["cash"]
    )
    holdings_rows = connection.execute("SELECT ticker, shares FROM holdings").fetchall()
    shares = {ticker: 0.0 for ticker in tickers}
    shares.update({row["ticker"]: float(row["shares"]) for row in holdings_rows})
    equity_at_open = cash + sum(shares[ticker] * float(fill_values[ticker]) for ticker in tickers)
    if not np.isfinite(equity_at_open) or equity_at_open <= 0:
        raise ValueError("Paper-account equity must be positive before rebalancing")

    target_weights = json.loads(pending["target_weights_json"])
    target_shares = {
        ticker: equity_at_open * float(target_weights.get(ticker, 0.0)) / float(fill_values[ticker])
        for ticker in tickers
    }
    deltas = {ticker: target_shares[ticker] - shares[ticker] for ticker in tickers}
    cost_rate = transaction_cost_bps / 10_000.0
    fill_day = pd.Timestamp(fill_date).date().isoformat()
    signal_day = signal_date.date().isoformat()

    for ticker in tickers:
        quantity = min(-deltas[ticker], shares[ticker]) if deltas[ticker] < 0 else 0.0
        if quantity <= 1e-10:
            continue
        price = float(fill_values[ticker])
        fee = quantity * price * cost_rate
        cash += quantity * price - fee
        shares[ticker] -= quantity
        connection.execute(
            """INSERT INTO trades
            (fill_date, ticker, side, shares, price, fee, signal_date)
            VALUES (?, ?, 'SELL', ?, ?, ?, ?)""",
            (fill_day, ticker, quantity, price, fee, signal_day),
        )

    desired_buys = {
        ticker: deltas[ticker] for ticker in tickers if deltas[ticker] > 1e-10
    }
    desired_cost = sum(
        quantity * float(fill_values[ticker]) * (1.0 + cost_rate)
        for ticker, quantity in desired_buys.items()
    )
    buy_scale = min(1.0, cash / desired_cost) if desired_cost > 0 else 0.0
    for ticker, desired_quantity in desired_buys.items():
        quantity = desired_quantity * buy_scale
        if quantity <= 1e-10:
            continue
        price = float(fill_values[ticker])
        fee = quantity * price * cost_rate
        cash -= quantity * price + fee
        shares[ticker] += quantity
        connection.execute(
            """INSERT INTO trades
            (fill_date, ticker, side, shares, price, fee, signal_date)
            VALUES (?, ?, 'BUY', ?, ?, ?, ?)""",
            (fill_day, ticker, quantity, price, fee, signal_day),
        )

    if cash < -1e-6:
        raise RuntimeError("Paper rebalance exceeded available cash")
    cash = max(cash, 0.0)
    connection.execute("UPDATE account SET cash = ? WHERE id = 1", (cash,))
    connection.execute("DELETE FROM holdings")
    connection.executemany(
        "INSERT INTO holdings (ticker, shares) VALUES (?, ?)",
        [
            (ticker, quantity)
            for ticker, quantity in shares.items()
            if quantity > 1e-10
        ],
    )
    connection.execute("DELETE FROM pending_rebalances WHERE id = 1")


def update_paper_portfolio(
    price_data: pd.DataFrame,
    forecasts: pd.DataFrame,
    tickers: Sequence[str],
    initial_capital: float = 100_000.0,
    top_k: int = 5,
    transaction_cost_bps: float = 10.0,
    database_path: str | Path | None = None,
) -> PaperPortfolioState:
    """Queue monthly signal-based rebalances and fill them at the next shared open."""
    normalized_tickers = tuple(
        sorted({str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()})
    )
    if not normalized_tickers:
        raise ValueError("tickers must contain at least one ticker symbol")
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps must be finite and non-negative")
    if not isinstance(price_data, pd.DataFrame) or price_data.empty:
        raise ValueError("price_data must be a non-empty DataFrame")
    if not isinstance(forecasts, pd.DataFrame) or forecasts.empty:
        raise ValueError("forecasts must be a non-empty DataFrame")

    required_prices = {"date", "ticker", "open", "close"}
    required_forecasts = {"date", "ticker", "signal"}
    if missing := sorted(required_prices - set(price_data.columns)):
        raise ValueError(f"price_data is missing columns: {missing}")
    if missing := sorted(required_forecasts - set(forecasts.columns)):
        raise ValueError(f"forecasts are missing columns: {missing}")

    prices = price_data.loc[:, ["date", "ticker", "open", "close"]].copy()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce", utc=True).dt.tz_localize(None)
    prices["ticker"] = prices["ticker"].astype("string").str.strip().str.upper()
    for column in ("open", "close"):
        prices[column] = pd.to_numeric(prices[column], errors="coerce")
    if prices["date"].isna().any() or prices["ticker"].isna().any():
        raise ValueError("price_data must have valid dates and tickers")
    if prices.duplicated(["date", "ticker"]).any():
        raise ValueError("price_data must contain at most one row per date and ticker")
    prices = prices.loc[prices["ticker"].isin(normalized_tickers)]
    if prices.empty or set(prices["ticker"].unique()) != set(normalized_tickers):
        raise ValueError("price_data must include observations for every paper-account ticker")
    invalid_prices = prices[["open", "close"]].notna() & prices[["open", "close"]].le(0)
    if invalid_prices.any().any():
        raise ValueError("available open and close prices must be positive")

    signals = forecasts.loc[:, ["date", "ticker", "signal"]].copy()
    signals["date"] = pd.to_datetime(signals["date"], errors="coerce", utc=True).dt.tz_localize(None)
    signals["ticker"] = signals["ticker"].astype("string").str.strip().str.upper()
    signals["signal"] = pd.to_numeric(signals["signal"], errors="coerce")
    if signals["date"].isna().any() or signals["ticker"].isna().any():
        raise ValueError("forecasts must have valid dates and tickers")
    if not np.isfinite(signals["signal"].to_numpy(dtype=float)).all():
        raise ValueError("forecast signals must be finite")
    if signals.duplicated(["date", "ticker"]).any():
        raise ValueError("forecasts must contain at most one signal per date and ticker")

    latest_date = prices["date"].max()
    latest_prices = prices.loc[prices["date"].eq(latest_date)]
    latest_signals = signals.loc[signals["date"].eq(latest_date)].sort_values("ticker")
    if set(latest_prices["ticker"].unique()) != set(normalized_tickers):
        raise ValueError("latest price session is missing one or more account tickers")
    if set(latest_signals["ticker"].unique()) != set(normalized_tickers):
        raise ValueError("latest forecasts must contain one signal for every account ticker")
    if latest_prices[["open", "close"]].isna().any().any():
        raise ValueError("latest session must contain open and close prices for all tickers")

    target_weights = _target_weights(latest_signals, normalized_tickers, top_k)
    period_key = latest_date.strftime("%Y-%m")
    path = Path(database_path) if database_path is not None else paper_account_path(normalized_tickers)
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        _create_schema(connection)
        with connection:
            account = connection.execute("SELECT * FROM account WHERE id = 1").fetchone()
            expected_tickers_json = json.dumps(normalized_tickers)
            if account is None:
                connection.execute(
                    """INSERT INTO account
                    (id, initial_capital, cash, tickers_json, last_rebalance_period)
                    VALUES (1, ?, ?, ?, NULL)""",
                    (initial_capital, initial_capital, expected_tickers_json),
                )
            elif account["tickers_json"] != expected_tickers_json:
                raise ValueError("Existing paper account uses a different ticker universe")

            _execute_pending_rebalance(
                connection,
                prices,
                normalized_tickers,
                transaction_cost_bps,
            )
            account = connection.execute("SELECT * FROM account WHERE id = 1").fetchone()
            pending = connection.execute(
                "SELECT id FROM pending_rebalances WHERE id = 1"
            ).fetchone()
            last_period = account["last_rebalance_period"]
            if pending is None and (last_period is None or period_key > last_period):
                connection.execute(
                    """INSERT INTO pending_rebalances
                    (id, signal_date, period_key, target_weights_json)
                    VALUES (1, ?, ?, ?)""",
                    (
                        latest_date.date().isoformat(),
                        period_key,
                        json.dumps(target_weights, sort_keys=True),
                    ),
                )
                connection.execute(
                    "UPDATE account SET last_rebalance_period = ? WHERE id = 1",
                    (period_key,),
                )

            cash = float(
                connection.execute("SELECT cash FROM account WHERE id = 1").fetchone()["cash"]
            )
            holdings_rows = connection.execute("SELECT ticker, shares FROM holdings").fetchall()
            holding_shares = {row["ticker"]: float(row["shares"]) for row in holdings_rows}
            current_prices = latest_prices.set_index("ticker")["close"]
            holdings_value = sum(
                holding_shares.get(ticker, 0.0) * float(current_prices[ticker])
                for ticker in normalized_tickers
            )
            equity = cash + holdings_value
            pending_row = connection.execute(
                "SELECT signal_date, target_weights_json FROM pending_rebalances WHERE id = 1"
            ).fetchone()
            connection.execute(
                """INSERT INTO snapshots
                (date, cash, holdings_value, equity, total_return, pending_rebalance)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    cash = excluded.cash,
                    holdings_value = excluded.holdings_value,
                    equity = excluded.equity,
                    total_return = excluded.total_return,
                    pending_rebalance = excluded.pending_rebalance""",
                (
                    latest_date.date().isoformat(),
                    cash,
                    holdings_value,
                    equity,
                    equity / float(account["initial_capital"]) - 1.0,
                    int(pending_row is not None),
                ),
            )

        holdings = pd.read_sql_query(
            "SELECT ticker, shares FROM holdings ORDER BY ticker", connection
        )
        if holdings.empty:
            holdings = pd.DataFrame(columns=["ticker", "shares", "close", "market_value"])
        else:
            holdings["close"] = holdings["ticker"].map(current_prices)
            holdings["market_value"] = holdings["shares"] * holdings["close"]
        trades = pd.read_sql_query(
            "SELECT fill_date, ticker, side, shares, price, fee, signal_date "
            "FROM trades ORDER BY id",
            connection,
        )
        snapshots = pd.read_sql_query(
            "SELECT date, cash, holdings_value, equity, total_return, pending_rebalance "
            "FROM snapshots ORDER BY date",
            connection,
        )

    pending_weights = (
        json.loads(pending_row["target_weights_json"])
        if pending_row is not None
        else {}
    )
    return PaperPortfolioState(
        as_of=latest_date,
        initial_capital=float(account["initial_capital"]),
        cash=cash,
        holdings_value=holdings_value,
        equity=equity,
        total_return=equity / float(account["initial_capital"]) - 1.0,
        pending_rebalance=pending_row is not None,
        pending_signal_date=pending_row["signal_date"] if pending_row is not None else None,
        target_weights=pd.DataFrame(
            [{"ticker": ticker, "target_weight": weight} for ticker, weight in pending_weights.items()]
        ),
        holdings=holdings,
        trades=trades,
        snapshots=snapshots,
    )
