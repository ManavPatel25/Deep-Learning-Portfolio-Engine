# Deep Learning Portfolio Engine

A quantitative research application for testing whether machine-learning and
deep-learning return forecasts can improve portfolio performance after
transaction costs. It downloads market data, builds features, compares models
using chronological validation, backtests the selected model, and presents
results in a Streamlit dashboard.

> **Research software only.** The paper account uses virtual capital and does
> not connect to a broker or place real orders. Results are historical and are
> not investment advice or a guarantee of future performance.

## What is implemented

- Yahoo Finance market-data download and preprocessing, with optional
  exchange-calendar-aware filtering.
- Historical feature and next-session return-target generation.
- Classical model tournament: Random Forest, Gradient Boosting, and
  Histogram Gradient Boosting.
- Deep-learning tournament: LSTM, GRU, and temporal convolutional network
  (TCN); plus an expanding-window walk-forward tournament with a Transformer.
- Chronological evaluation, transaction-cost-aware backtesting, and
  risk/performance metrics. Candidates are selected on validation net Sharpe,
  not held-out test results.
- Portfolio allocation methods including positive-signal top-K,
  mean-variance, minimum-volatility, and risk parity.
- Streamlit dashboard with latest forecasts, held-out equity curve, persistent
  paper-portfolio state, and JSON/CSV tournament exports.
- Research report and presentation in [`reports/`](reports/).

## Repository layout

```text
app.py                              Streamlit dashboard
deep_learning_portfolio_engine/    Data, features, models, backtesting, portfolio
data/raw/                           Downloaded source data (local, git-ignored)
data/processed/                     Processed data and paper-account database
reports/                            Research report and presentation
reports/generated/                  Dashboard JSON/CSV exports (git-ignored)
tests/                              Automated tests
```

## Requirements and setup

Python 3.10 or newer is required. Create a virtual environment and install the
project dependencies:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS/Linux**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dashboard downloads data from Yahoo Finance, so an internet connection is
required when running a tournament.

## Run the dashboard

From the repository root, with the environment activated:

```bash
streamlit run app.py
```

Enter comma-separated ticker symbols and a history start date, then choose a
classical, deep-learning, or walk-forward tournament. Set the long top-K count
and transaction cost in basis points before running. The app downloads through
the latest available market session, trains and evaluates candidates, and
displays the validation leaderboard, held-out test metrics, latest next-session
forecasts, and a test-period equity curve after transaction costs.

Forecast inputs with missing or non-finite features are filled using medians
from labeled training history; the dashboard flags affected rows.

## Data and generated outputs

- Raw and processed market files belong under `data/raw/` and
  `data/processed/`; these local data files are excluded from Git.
- The paper-trading account is stored in a ticker-universe-specific SQLite
  database under `data/processed/`. It starts with $100,000 of virtual capital,
  targets positive forecasts using a long-only top-K portfolio, and queues
  monthly rebalances for the next shared session open. Run the dashboard again
  after new market data is available to process pending orders.
- Tournament JSON, leaderboard CSV, and held-out prediction CSV files are
  written under `reports/generated/` and are excluded from Git.
- The dashboard provides download buttons for the leaderboard and held-out
  predictions.

The paper account is a local simulation: it does not place real orders or run
between dashboard executions. Keep a backup of any local SQLite account or
market data you want to retain; local data is not committed to the repository.

## Run tests and lint

```bash
python -m pytest
ruff check .
```

## Research materials and results

- [Initial research report](reports/final_report.md)
- [Presentation deck](reports/final_presentation.pptx)
- [Presentation outline](reports/presentation_outline.md)

The initial experiments used AAPL and MSFT daily data from 2020 through 2024.
Gradient Boosting led the reported classical validation round; GRU led the
standard deep-learning round and a separate walk-forward round. The standard
deep-learning round had a negative held-out 2024 result. Validation protocols
and results from separate rounds are not directly comparable. Since 2024 was
examined repeatedly, it should not be treated as an untouched final holdout;
the report documents the metrics, limitations, and next steps.

## Reusable Python modules

The package can also be used without the dashboard. For example, to download
data, create features, and run a classical tournament:

```python
from deep_learning_portfolio_engine.data.loader import download_market_data
from deep_learning_portfolio_engine.features import build_feature_matrix
from deep_learning_portfolio_engine.models import run_classical_model_tournament

prices = download_market_data(
    ["AAPL", "MSFT"],
    start="2020-01-01",
    end="2025-01-01",
)
features = build_feature_matrix(prices)
result = run_classical_model_tournament(
    features,
    top_k=1,
    transaction_cost_bps=10,
)

print(result.leaderboard)
print("Selected model:", result.winner)
print("Held-out test metrics:", result.test_metrics)
```

For optimizer methods, see
`deep_learning_portfolio_engine.portfolio.optimize_portfolio_weights`.
Read [CONTRIBUTING.md](CONTRIBUTING.md) and
[docs/COLLABORATION.md](docs/COLLABORATION.md) before collaborating.
