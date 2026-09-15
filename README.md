# Deep Learning Portfolio Engine

**Deep Learning Portfolio Engine: A Deep Learning Quant Research and Portfolio Optimization Engine**

Deep Learning Portfolio Engine is a quantitative research platform. It downloads market data, engineers trading factors, trains machine learning and deep learning models, constructs portfolios, backtests strategies, and reports risk-adjusted performance.

## Project Goal

Build a modular research engine that answers:

> Can deep learning based return forecasting improve portfolio performance compared to traditional rule-based and machine learning strategies under realistic backtesting conditions?

## Planned Modules

- Data ingestion and cleaning
- Technical and statistical feature engineering
- Alpha signal research
- Baseline trading strategies
- Machine learning models
- Deep learning models: LSTM, GRU, TCN, Transformer
- Portfolio construction and optimization
- Walk-forward backtesting
- Risk analytics
- Streamlit dashboard
- Final report and presentation assets

## 8-Week Roadmap

| Week | Focus | Deliverable |
| --- | --- | --- |
| 1 | Data foundation | Download, clean, store market data and create features |
| 2 | Backtesting | Baseline strategies, transaction costs, benchmark comparison |
| 3 | Risk analytics | Sharpe, Sortino, drawdown, VaR, CVaR, alpha, beta |
| 4 | ML models | Random Forest or Gradient Boosting baseline |
| 5 | Deep learning | LSTM, GRU, Temporal CNN |
| 6 | Advanced deep learning | Transformer encoder and walk-forward validation |
| 7 | Portfolio engine | Top-K, mean-variance, minimum volatility, risk parity |
| 8 | Product polish | Streamlit dashboard, final report, presentation |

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

## NVIDIA NIM / Nemotron

The engine can call a hosted Nemotron model through NVIDIA's OpenAI-compatible NIM API.
Set the API key in the VS Code terminal before running Python:

```powershell
$env:NIM_API_KEY = "your-nvidia-api-key"
```

Then use the client from Python:

```python
from deep_learning_portfolio_engine.models.nim import NimClient

client = NimClient()
answer = client.chat("Summarize the latest portfolio risk signals.")
print(answer)
```

Optional settings are `NIM_MODEL` and `NIM_BASE_URL`.

To have Nemotron propose a complete replacement for one file, review the returned
text first, then call the same method with `apply=True`:

```python
from deep_learning_portfolio_engine.models.nim import NimClient

client = NimClient()
replacement = client.edit_file(
	"data/raw/dataextract.py",
	"Add a function that loads a CSV with pandas and returns a DataFrame.",
)
print(replacement)

# After reviewing the preview:
client.edit_file(
	"data/raw/dataextract.py",
	"Add a function that loads a CSV with pandas and returns a DataFrame.",
	apply=True,
)
```

Edits are restricted to the workspace root. Rotate any API key that has been
shared in chat or shell history.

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

The first working pipeline will be added in Week 1.
