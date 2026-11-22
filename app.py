"""Streamlit research dashboard for chronological model tournaments."""

from datetime import date
from pathlib import Path

import plotly.express as px
import streamlit as st

from deep_learning_portfolio_engine.backtest import run_backtest
from deep_learning_portfolio_engine.data.loader import (
    download_market_data,
    preprocess_market_data,
)
from deep_learning_portfolio_engine.features import build_feature_matrix
from deep_learning_portfolio_engine.models import (
    predict_latest_classical,
    predict_latest_deep,
    run_classical_model_tournament,
    run_deep_learning_tournament,
)
from deep_learning_portfolio_engine.portfolio import update_paper_portfolio
from deep_learning_portfolio_engine.reports import write_model_tournament_report

st.set_page_config(page_title="Deep Learning Portfolio Engine", layout="wide")
st.title("Deep Learning Portfolio Engine")
st.caption("Research workflow with chronological splits and net-Sharpe model selection.")

tickers_input = st.text_input("Ticker symbols (comma-separated)", value="AAPL, MSFT")
start_date = st.date_input("History starts on", value=date(2020, 1, 1))
st.caption("Each run downloads fresh Yahoo Finance data through the latest available session.")

model_family = st.selectbox(
    "Tournament",
    (
        "Classical: Random Forest / Gradient Boosting / HistGradientBoosting",
        "Deep: LSTM / GRU / TCN",
        "Walk-forward: LSTM / GRU / Transformer",
    ),
)
top_k = st.number_input("Long top-K assets", min_value=1, max_value=100, value=5)
transaction_cost_bps = st.number_input(
    "Transaction cost (basis points per traded dollar)",
    min_value=0.0,
    max_value=1000.0,
    value=10.0,
)

if st.button("Download latest data and run tournament", type="primary"):
    tickers = list(
        dict.fromkeys(
            ticker.strip().upper()
            for ticker in tickers_input.split(",")
            if ticker.strip()
        )
    )
    if not tickers:
        st.error("Enter at least one ticker symbol.")
        st.stop()

    with st.spinner("Training candidates and evaluating them chronologically..."):
        raw_data = download_market_data(
            tickers,
            start=start_date.isoformat(),
            end=None,
        )
        clean_data, data_audit = preprocess_market_data(
            raw_data,
            required_columns=("date", "ticker", "close"),
            fill_method="forward",
        )
        feature_data = build_feature_matrix(clean_data)

        if model_family.startswith("Classical"):
            result = run_classical_model_tournament(
                feature_data,
                top_k=int(top_k),
                transaction_cost_bps=transaction_cost_bps,
            )
            latest_forecasts = predict_latest_classical(feature_data, result)
        elif model_family.startswith("Deep:"):
            result = run_deep_learning_tournament(
                feature_data,
                top_k=int(top_k),
                transaction_cost_bps=transaction_cost_bps,
            )
            latest_forecasts = predict_latest_deep(feature_data, result)
        else:
            result = run_deep_learning_tournament(
                feature_data,
                top_k=int(top_k),
                transaction_cost_bps=transaction_cost_bps,
                candidate_models=("lstm", "gru", "transformer"),
                validation_folds=3,
            )
            latest_forecasts = predict_latest_deep(feature_data, result)
        paper_state = update_paper_portfolio(
            clean_data,
            latest_forecasts,
            tickers,
            initial_capital=100_000.0,
            top_k=int(top_k),
            transaction_cost_bps=transaction_cost_bps,
        )

    left, middle, right = st.columns(3)
    left.metric("Rows after cleaning", f"{len(clean_data):,}")
    middle.metric("Tickers", clean_data["ticker"].nunique())
    right.metric("Latest available session", clean_data["date"].max().date().isoformat())
    st.caption(f"Data-quality warnings: {data_audit['quality_warnings']}")
    st.subheader(f"Selected model: {result.winner}")
    st.dataframe(result.leaderboard, use_container_width=True)
    st.json(result.test_metrics)

    st.subheader("Latest next-session forecasts")
    forecast_display = latest_forecasts.assign(
        predicted_return_pct=latest_forecasts["signal"] * 100
    ).drop(columns="signal").sort_values(
        "predicted_return_pct", ascending=False
    )
    if latest_forecasts["imputed_feature_count"].gt(0).any():
        st.warning(
            "Some latest model inputs were missing or non-finite and were replaced "
            "with medians from labeled training history. See imputed_feature_count "
            "in the forecast table."
        )
    st.dataframe(forecast_display, use_container_width=True)

    st.subheader("Persistent paper portfolio")
    st.caption(
        "Virtual $100,000 account; long-only top-K, rebalanced monthly. "
        "Orders fill at the next shared Yahoo Finance session open. "
        "No broker orders are sent. Run the dashboard again when new data is available "
        "to process pending orders."
    )
    cash_column, holdings_column, equity_column, return_column = st.columns(4)
    cash_column.metric("Cash", f"${paper_state.cash:,.2f}")
    holdings_column.metric("Holdings value", f"${paper_state.holdings_value:,.2f}")
    equity_column.metric("Account equity", f"${paper_state.equity:,.2f}")
    return_column.metric("Total return", f"{paper_state.total_return:.2%}")
    if paper_state.pending_rebalance:
        st.info(
            "Rebalance queued from "
            f"{paper_state.pending_signal_date}; it will execute only when a later "
            "session's open is present in downloaded data."
        )
        st.dataframe(paper_state.target_weights, use_container_width=True)
    else:
        st.caption("No rebalance is waiting for a later market session.")
    st.write("Current holdings")
    st.dataframe(paper_state.holdings, use_container_width=True)
    st.write("Paper trade history")
    st.dataframe(paper_state.trades.tail(20), use_container_width=True)

    daily_results = run_backtest(
        result.test_predictions,
        top_k=int(top_k),
        transaction_cost_bps=transaction_cost_bps,
    )
    daily_results["equity"] = (1.0 + daily_results["net_return"]).cumprod()
    figure = px.line(
        daily_results,
        x="date",
        y="equity",
        title="Held-out test-period equity (after transaction costs)",
    )
    st.plotly_chart(figure, use_container_width=True)

    report_files = write_model_tournament_report(
        result,
        Path("reports") / "generated" / "latest_tournament.json",
    )
    st.success(f"Report written to {report_files['report']}")
    st.download_button(
        "Download validation leaderboard",
        result.leaderboard.to_csv(index=False),
        file_name="validation_leaderboard.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download held-out predictions",
        result.test_predictions.to_csv(index=False),
        file_name="test_predictions.csv",
        mime="text/csv",
    )
