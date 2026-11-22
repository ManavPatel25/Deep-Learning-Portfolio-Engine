# Deep Learning Portfolio Engine

**Deep Learning Portfolio Engine: A Deep Learning Quant Research and Portfolio Optimization Engine**

Deep Learning Portfolio Engine is a quantitative research platform. It downloads market data, engineers trading factors, trains machine learning and deep learning models, constructs portfolios, backtests strategies, and reports risk-adjusted performance.

## Project Goal

Build a modular research engine that answers:

> Can deep learning based return forecasting improve portfolio performance compared to traditional rule-based and machine learning strategies under realistic backtesting conditions?

## Planned Modules

- Data ingestion and cleaning
- Technical and statistical feature engineering
- Signal backtesting with transaction costs and risk-adjusted evaluation
- Alpha signal research
- Baseline trading strategies
- Machine learning models
- Deep learning models: LSTM, GRU, TCN, Transformer
- Portfolio construction and optimization
- Walk-forward backtesting
- Risk analytics
- Streamlit dashboard
- Final report and presentation assets

## Current Progress

- **Complete:** Market-data ingestion/preprocessing and feature/target generation.
- **Complete:** Signal backtesting and portfolio performance/risk metrics.
- **Complete:** First three-model classical tournament and validation-based champion selection.
- **Complete:** First three-model deep-learning tournament (LSTM, GRU, and TCN).
- **Complete:** Expanding-window walk-forward comparison with a Transformer candidate.
- **Complete:** Top-K, mean-variance, minimum-volatility, and risk-parity allocation.
- **Implemented:** Streamlit dashboard and JSON/CSV tournament report export.
- **Complete:** Initial research report and PowerPoint presentation.

Each modeling phase will compare three candidates on the same chronological,
out-of-sample evaluation. The champion is selected by net annualized Sharpe
ratio after transaction costs; forecast error, drawdown, and turnover are
reported as supporting diagnostics. Models must not be selected using the
held-out test period. The classical phase currently compares Random Forest,
Gradient Boosting, and Histogram Gradient Boosting.

Initial AAPL/MSFT Yahoo Finance runs (2020-2024) selected Gradient Boosting
from the classical candidates (validation net Sharpe 1.421; held-out 2024 net
Sharpe 0.197) and GRU from the deep-learning candidates (validation net Sharpe
1.345; held-out 2024 net Sharpe -0.273). These are separate within-phase
selections; the classical model currently leads on the shared validation
period. In a separate three-fold walk-forward round, GRU beat LSTM and
Transformer on the aggregate validation windows (net Sharpe 0.575) and had
held-out 2024 net Sharpe 0.296. Results from different validation protocols
are not directly ranked against each other. The negative initial deep-model
test result is retained rather than hidden.

## 8-Week Roadmap

| Week | Focus | Deliverable | Status |
| --- | --- | --- | --- |
| 1 | Data foundation and features | Download, clean, store market data and create features | Complete |
| 2 | Backtesting | Baseline strategies, transaction costs, benchmark comparison | Complete |
| 3 | Risk analytics | Sharpe, Sortino, drawdown, VaR, CVaR, alpha, beta | Complete |
| 4 | ML models | Three classical forecasting candidates and champion selection | Complete |
| 5 | Deep learning | LSTM, GRU, Temporal CNN comparison | Complete |
| 6 | Advanced deep learning | Transformer encoder and walk-forward validation | Complete |
| 7 | Portfolio engine | Top-K, mean-variance, minimum volatility, risk parity | Complete |
| 8 | Product polish | Streamlit dashboard, final report, presentation | Complete |

## Collaboration Workflow

Use branches so both project partners can work safely:

- `main`: stable project version
- `dev`: active development
- `feature/data-engine`: data and feature pipeline
- `feature/models`: ML and deep learning models
- `feature/portfolio-engine`: portfolio optimization and backtesting
- `feature/dashboard`: Streamlit dashboard
- `feature/docs-report`: report, diagrams, and presentation

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/COLLABORATION.md](docs/COLLABORATION.md) before starting shared work.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To download raw market data from Yahoo Finance and save it locally:

```python
from deep_learning_portfolio_engine.data.loader import download_market_data

data = download_market_data(
	tickers=["AAPL", "MSFT"],
	start="2020-01-01",
	end="2025-01-01",
	output_path="data/raw/prices.csv",
)
print(data.head())
```

For holiday-aware preprocessing, pass an exchange calendar such as `XNYS`:

```python
from deep_learning_portfolio_engine.data.loader import preprocess_market_data, save_market_data

clean, audit = preprocess_market_data(
	data,
	required_columns=["date", "open", "high", "low", "close", "volume"],
	expected_frequency="D",
	remove_non_trading_days=True,
	exchange_calendar="XNYS",
)
save_market_data(clean, "data/processed/prices.csv")
```

Downloaded files under `data/raw/` and `data/processed/` are ignored by Git;
`.gitkeep` preserves those directories.

Run the test suite with `python -m pytest`.

To run the classical model tournament on the downloaded market data:

```python
from deep_learning_portfolio_engine.data.loader import download_market_data
from deep_learning_portfolio_engine.features import build_feature_matrix
from deep_learning_portfolio_engine.models import run_classical_model_tournament

prices = download_market_data(["AAPL", "MSFT"], start="2020-01-01", end="2025-01-01")
features = build_feature_matrix(prices)
result = run_classical_model_tournament(features, top_k=1, transaction_cost_bps=10)
print(result.leaderboard)
print("Selected:", result.winner)
print("Held-out test:", result.test_metrics)
```

Launch the dashboard with `streamlit run app.py`. Enter ticker symbols and a
start date, then run a classical, deep-learning, or walk-forward tournament.
Each run downloads fresh Yahoo Finance data with no fixed end date, so it uses
the latest available market session. Reports and CSV result tables are written
under `reports/generated/` (ignored by Git).

The dashboard also refits the selected champion on all available labeled
history, displays the latest next-session return forecasts, and updates a
persistent long-only paper account with $100,000 of virtual starting capital.
Latest forecast rows with missing or non-finite features use medians from
labeled training history; the dashboard flags these rows and displays the
number of imputed features.
The account targets the top-K positive forecasts and queues a rebalance once
per month. Orders are filled at the next shared session open found in the
downloaded data; transaction costs use the basis-point setting. The account,
holdings, trades, and daily snapshots are stored locally in a ticker-universe-
specific SQLite file under `data/processed/`. The first run queues orders but
does not simulate a fill at the signal-day close. Run the dashboard again after
new market data is available to process pending orders and refresh the account.
This is a research simulation only: no broker is connected, and it does not
send real orders or run autonomously between dashboard executions.

The initial research report is in [reports/final_report.md](reports/final_report.md);
the seven-slide deck is [reports/final_presentation.pptx](reports/final_presentation.pptx).
Regenerate the deck with `python reports/build_presentation.py`.

For optimizer methods, estimate annualized moments from daily returns and pass
them to `optimize_portfolio_weights` in
`deep_learning_portfolio_engine.portfolio`.
