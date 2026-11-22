import pandas as pd
import pytest

from deep_learning_portfolio_engine.portfolio import update_paper_portfolio


def _prices(dates, aaa_open, aaa_close, bbb_open, bbb_close):
    rows = []
    for date, a_open, a_close, b_open, b_close in zip(
        dates, aaa_open, aaa_close, bbb_open, bbb_close
    ):
        rows.extend(
            [
                {"date": date, "ticker": "AAA", "open": a_open, "close": a_close},
                {"date": date, "ticker": "BBB", "open": b_open, "close": b_close},
            ]
        )
    return pd.DataFrame(rows)


def _forecasts(date, aaa_signal, bbb_signal):
    return pd.DataFrame(
        {
            "date": [date, date],
            "ticker": ["AAA", "BBB"],
            "signal": [aaa_signal, bbb_signal],
        }
    )


def test_paper_account_queues_then_fills_at_next_open(tmp_path):
    first_date = pd.Timestamp("2026-01-30")
    first_run = update_paper_portfolio(
        _prices([first_date], [100], [100], [50], [50]),
        _forecasts(first_date, 0.02, -0.01),
        ["AAA", "BBB"],
        top_k=1,
        database_path=tmp_path / "paper.sqlite",
    )

    assert first_run.cash == pytest.approx(100_000)
    assert first_run.holdings.empty
    assert first_run.pending_rebalance
    assert first_run.pending_signal_date == "2026-01-30"
    assert first_run.target_weights.set_index("ticker").loc["AAA", "target_weight"] == 1.0
    assert first_run.trades.empty

    next_date = pd.Timestamp("2026-02-02")
    second_run = update_paper_portfolio(
        _prices(
            [first_date, next_date],
            [100, 110],
            [100, 115],
            [50, 45],
            [50, 47],
        ),
        _forecasts(next_date, -0.01, 0.03),
        ["AAA", "BBB"],
        top_k=1,
        database_path=tmp_path / "paper.sqlite",
    )

    assert second_run.trades.loc[0, "fill_date"] == "2026-02-02"
    assert second_run.trades.loc[0, "side"] == "BUY"
    assert second_run.trades.loc[0, "ticker"] == "AAA"
    assert second_run.trades.loc[0, "price"] == pytest.approx(110)
    assert second_run.trades.loc[0, "fee"] == pytest.approx(99.9001)
    assert second_run.holdings.loc[0, "ticker"] == "AAA"
    assert second_run.equity == pytest.approx(second_run.cash + second_run.holdings_value)
    assert second_run.pending_rebalance
    assert second_run.pending_signal_date == "2026-02-02"


def test_paper_account_does_not_duplicate_pending_orders_or_fills(tmp_path):
    date = pd.Timestamp("2026-03-02")
    prices = _prices([date], [100], [101], [50], [51])
    forecasts = _forecasts(date, 0.02, -0.01)
    database_path = tmp_path / "paper.sqlite"

    first = update_paper_portfolio(
        prices, forecasts, ["AAA", "BBB"], database_path=database_path
    )
    repeated = update_paper_portfolio(
        prices, forecasts, ["AAA", "BBB"], database_path=database_path
    )

    assert first.pending_rebalance
    assert repeated.pending_rebalance
    assert repeated.trades.empty
    assert len(repeated.snapshots) == 1


def test_paper_account_rebalances_by_selling_then_buying_at_next_open(tmp_path):
    first_date = pd.Timestamp("2026-01-30")
    second_date = pd.Timestamp("2026-02-02")
    third_date = pd.Timestamp("2026-02-03")
    database_path = tmp_path / "paper.sqlite"

    update_paper_portfolio(
        _prices([first_date], [100], [100], [50], [50]),
        _forecasts(first_date, 0.02, -0.01),
        ["AAA", "BBB"],
        top_k=1,
        database_path=database_path,
    )
    update_paper_portfolio(
        _prices(
            [first_date, second_date],
            [100, 110],
            [100, 112],
            [50, 55],
            [50, 57],
        ),
        _forecasts(second_date, -0.01, 0.03),
        ["AAA", "BBB"],
        top_k=1,
        database_path=database_path,
    )

    state = update_paper_portfolio(
        _prices(
            [first_date, second_date, third_date],
            [100, 110, 120],
            [100, 112, 121],
            [50, 55, 60],
            [50, 57, 61],
        ),
        _forecasts(third_date, -0.02, 0.04),
        ["AAA", "BBB"],
        top_k=1,
        database_path=database_path,
    )

    february_trades = state.trades.loc[state.trades["fill_date"].eq("2026-02-03")]
    assert february_trades["side"].tolist() == ["SELL", "BUY"]
    assert february_trades["ticker"].tolist() == ["AAA", "BBB"]
    assert state.holdings["ticker"].tolist() == ["BBB"]
    assert state.cash >= 0
    assert state.equity == pytest.approx(state.cash + state.holdings_value)
    assert not state.pending_rebalance


def test_paper_account_rejects_mismatched_ticker_universe(tmp_path):
    date = pd.Timestamp("2026-03-02")
    database_path = tmp_path / "paper.sqlite"
    prices = _prices([date], [100], [101], [50], [51])

    update_paper_portfolio(
        prices,
        _forecasts(date, 0.02, -0.01),
        ["AAA", "BBB"],
        database_path=database_path,
    )

    with pytest.raises(ValueError, match="different ticker universe"):
        update_paper_portfolio(
            prices,
            _forecasts(date, 0.02, -0.01).iloc[:1],
            ["AAA"],
            database_path=database_path,
        )
