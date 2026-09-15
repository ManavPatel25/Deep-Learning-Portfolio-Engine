# Contributing to Deep Learning Portfolio Engine

Deep Learning Portfolio Engine is designed to keep `main` stable while allowing independent work.

## Branch Strategy

- `main`: stable submitted version only
- `dev`: active development branch
- `feature/<area-name>`: individual work branches

Recommended feature branches:

- `feature/data-engine`
- `feature/backtesting`
- `feature/risk-analytics`
- `feature/ml-models`
- `feature/deep-learning`
- `feature/portfolio-engine`
- `feature/dashboard`
- `feature/report`

## Daily Workflow

1. Start from the latest `dev`.
2. Create a feature branch.
3. Make small commits with clear messages.
4. Open a pull request into `dev`.
5. Review changes before merging.
6. Merge `dev` into `main` only when a milestone is stable.

## Pull Request Rules

Before merging:

- The code should run locally.
- The change should match the project roadmap.
- Any new model, strategy, or metric should be documented.
- Any data leakage risk should be checked.
- The dashboard should still open if UI files were changed.

## Commit Message Style

Use short, clear messages:

```text
Add yfinance data loader
Implement RSI and MACD features
Add baseline backtest metrics
Fix portfolio weight normalization
Update Week 1 report section
```

## Partner Roles

Suggested split:

| Area | Primary Owner | Secondary Reviewer |
| --- | --- | --- |
| Data and features | Partner 1 | Partner 2 |
| Backtesting and metrics | Partner 1 | Partner 2 |
| Portfolio optimization | Partner 2 | Partner 1 |
| Dashboard | Partner 2 | Partner 1 |
| Deep learning models | Partner 1 | Partner 2 |
| Report and presentation | Both | Both |

These roles are flexible. Both partners can edit any part of the project when needed.

## Important Project Rules

- Do not commit large raw datasets.
- Do not commit virtual environments.
- Do not use future data in features or targets.
- Keep notebooks for experiments, but move reusable logic into the `deep_learning_portfolio_engine/` package.
- Prefer simple, explainable baselines before advanced deep learning.
- Every result in the report should be reproducible from the code.
