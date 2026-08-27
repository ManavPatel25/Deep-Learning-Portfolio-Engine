# AlphaForge

**AlphaForge: A Deep Learning Quant Research and Portfolio Optimization Engine**

AlphaForge is a college minor project built as a serious quantitative research platform. It will download market data, engineer trading factors, train machine learning and deep learning models, construct portfolios, backtest strategies, and report risk-adjusted performance.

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

AlphaForge can call a hosted Nemotron model through NVIDIA's OpenAI-compatible NIM API.
Set the API key in the VS Code terminal before running Python:

```powershell
$env:NIM_API_KEY = "your-nvidia-api-key"
```

Then use the client from Python:

```python
from deepalpha.models.nim import NimClient

client = NimClient()
answer = client.chat("Summarize the latest portfolio risk signals.")
print(answer)
```

Optional settings are `NIM_MODEL` and `NIM_BASE_URL`.

The first working pipeline will be added in Week 1.
