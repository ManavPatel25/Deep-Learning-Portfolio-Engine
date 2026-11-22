# Deep Learning Portfolio Engine: Initial Research Report

## Executive summary

The first end-to-end research run compares classical regressors, recurrent and
convolutional networks, and an expanding-window advanced-model round. Models
are selected on chronological validation data by net annualized Sharpe ratio
after a 10-basis-point transaction cost. Forecast RMSE/MAE and drawdown are
reported as supporting measures.

The classical tournament selected Gradient Boosting (validation net Sharpe
1.421). A standard deep-learning tournament selected GRU (1.345), while the
separate three-fold walk-forward round selected GRU (0.575). The classical and
walk-forward test results were positive but modest; the standard deep-learning
test result was negative. No result should be interpreted as evidence of
future returns.

## Data and evaluation

- **Source:** Yahoo Finance daily data for AAPL and MSFT.
- **Date range:** 2020-01-01 through 2024-12-31 (the downloader's end date is
  exclusive).
- **Target:** Next-session close-to-close return.
- **Portfolio rule:** Long-only equal-weight top-K positive forecasts, with
  K=1 in these runs.
- **Trading cost:** 10 bps per dollar of turnover.
- **Evaluation:** Chronological train/validation/test partitions. The advanced
  round uses three expanding-window validation folds. Model selection uses
  validation net Sharpe, never test metrics.
- **Test window:** 2024-01-05 through 2024-12-30.

The same 2024 period has been examined across several model iterations, so it
is no longer an independent final holdout for future research decisions. Use
a later unseen period for the final confirmation.

## Classical model tournament

| Candidate | Validation net Sharpe | Validation net return | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| Gradient Boosting | 1.421 | 32.16% | 0.01413 | 0.01078 |
| Random Forest | 0.849 | 14.26% | 0.01501 | 0.01158 |
| Histogram Gradient Boosting | 0.375 | 5.24% | 0.01518 | 0.01177 |

Gradient Boosting was selected using the validation period. On the 2024 test
period it achieved net Sharpe 0.197, net total return 1.92%, annualized
volatility 22.17%, and maximum drawdown -17.50%. Test RMSE was 0.01345.

## Deep-learning tournament

| Candidate | Validation net Sharpe | Validation net return | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| GRU | 1.345 | 22.84% | 0.02128 | 0.01707 |
| LSTM | 1.038 | 18.91% | 0.01699 | 0.01342 |
| TCN | 0.351 | 5.16% | 0.01564 | 0.01219 |

GRU was selected on validation. Its 2024 test net return was -6.01%, net
Sharpe -0.273, and maximum drawdown -21.41%. The negative result is retained
to make the validation/test gap visible.

## Walk-forward advanced tournament

The advanced round compared LSTM, GRU, and Transformer over three expanding
validation windows. GRU was the winner with aggregate validation net Sharpe
0.575; LSTM scored 0.212 and Transformer 0.083. The selected GRU's held-out
2024 net return was 3.66%, net Sharpe 0.296, and maximum drawdown -11.57%.

This uses a different validation protocol from the preceding tournaments and
is not directly rankable against their validation scores.

## Portfolio construction

The portfolio module supports positive-signal top-K, constrained
mean-variance, minimum-volatility, and risk-parity allocation. A smoke run
estimated annualized moments from pre-2024 AAPL/MSFT returns and produced:

| Method | AAPL | MSFT |
| --- | ---: | ---: |
| Equal-weight top-K | 50.00% | 50.00% |
| Mean-variance (max weight 80%) | 80.00% | 20.00% |
| Minimum volatility (max weight 80%) | 43.64% | 56.36% |
| Risk parity | 49.29% | 50.71% |

These are in-sample allocations from the estimation window, not a held-out
portfolio-performance comparison.

## Limitations and next steps

- Two large-cap survivors are not a representative investment universe.
- The experiment does not model delistings, market impact, borrow costs, or
  detailed execution constraints.
- A fixed 10-bps turnover cost is a simplifying assumption.
- Reusing 2024 for multiple reported rounds weakens its value as a final
  confirmation period.
- Expand the universe, add a benchmark and corporate-action-aware returns,
  freeze the model-selection protocol, and evaluate once on a later untouched
  period before drawing stronger conclusions.

This report is for software and quantitative-research demonstration only; it
is not investment advice.
