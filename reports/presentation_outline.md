# Presentation Outline

## Slide 1 — Research question

Can return forecasting improve risk-adjusted portfolio performance after
transaction costs?

## Slide 2 — Data and safeguards

- AAPL/MSFT daily prices, 2020-2024
- Next-session return target and engineered historical features
- Chronological splits, validation-only model selection
- 10-bps turnover cost

## Slide 3 — Classical candidates

Compare Random Forest, Gradient Boosting, and Histogram Gradient Boosting.
Gradient Boosting led validation net Sharpe at 1.421.

## Slide 4 — Deep-learning candidates

Compare LSTM, GRU, and TCN. GRU led the standard validation round, but its
held-out 2024 net Sharpe was -0.273.

## Slide 5 — Walk-forward round

Compare LSTM, GRU, and Transformer across three expanding windows. GRU led
validation net Sharpe at 0.575 and had 2024 test net Sharpe 0.296.

## Slide 6 — Portfolio engine

Show top-K, mean-variance, minimum-volatility, and risk-parity allocations;
highlight that the displayed two-asset allocations are in-sample estimates.

## Slide 7 — Conclusions and caveats

- Validation ranking does not guarantee test-period results.
- The sample is small and the 2024 test period was reused across rounds.
- Next: broader universe, execution realism, benchmark, and a new untouched
  evaluation period.
- Research demonstration only; not investment advice.
