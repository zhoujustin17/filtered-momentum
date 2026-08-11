# Filtered Momentum

A cross-sectional momentum strategy on S&P 500 constituents, with three
additions to plain return ranking: volatility-adjusted scoring, a 200-day SMA
trend filter, and a persistence filter.

Originally built as a team project (Super Sharpe Shooters); this repository is
a rewritten implementation with the backtest machinery tested and the
methodology stated explicitly.

## The strategy

At each rebalance date `t`, using only data available at `t`:

| | |
|---|---|
| Momentum | `CR = Σ ln(P_s / P_{s-1})` over the last 60 trading days |
| Volatility | `σ = √252 · std(daily log returns, 60 days)` |
| Score | `S = CR / σ` — a pseudo-Sharpe, so a large move earned smoothly ranks above the same move earned in one jump |
| Trend filter | `P_t > SMA_200(t)` |
| Persistence filter | more than 60% of the last 60 days had a positive return |

The top 5 names by score among those passing both filters are held equally
weighted for 55 trading days, then the process repeats. A 30 bp cost is charged
per position per rebalance.

The economic argument: momentum is well documented (Jegadeesh & Titman 1993),
but ranking on raw return alone selects stocks whose gains came from a single
spike as readily as stocks in a stable trend. Dividing by volatility, requiring
a long-term uptrend, and requiring day-to-day consistency are three attempts to
separate the second from the first.

## Results

2000-01-03 to 2025-03-07. 115 non-overlapping 55-day periods, 20 names per
period, 30 bp per position per rebalance, next-day entry, point-in-time index
membership.

| | Filtered | Score only | Unfiltered control | SPY |
|---|---|---|---|---|
| CAGR | 12.63% | 12.97% | 20.52% | 7.52% |
| Annualised vol | 16.86% | 18.60% | 25.51% | 15.00% |
| Max drawdown | **-34.21%** | -49.04% | -50.99% | -48.29% |
| Sharpe | 0.55 | 0.53 | 0.70 | 0.29 |
| Sharpe std error | 0.22 | 0.21 | 0.22 | 0.21 |

"Score only" keeps the CR/sigma ranking and drops the two screens. The control
ranks on raw cumulative return with no screens at all, over the same universe,
dates, holding period and costs.

**The screens are drawdown insurance, and that is all they are.** They cost
0.34 points of annual return and they cut the worst drawdown by 14.8 points.
They barely move the Sharpe ratio, because they reduce return and risk in
roughly equal measure. Anyone selling this as improved signal quality is
describing something the data does not show.

That conclusion depends on the sample. Run the same code from 2016 and the
screens look like dead weight, costing 2.2 points of return while cutting
volatility by 0.1. There was no sustained bear market in those nine years for a
trend filter to avoid, so the insurance never paid out and only the premium was
visible. Both results are in this repo's history. The lesson is about sample
selection, not about moving averages.

Dividing momentum by volatility is not signal improvement either. It halves
return and halves risk, which is what happens when you hold a smaller position.

### Train and test

| | Train (through 2015) | Test (2016 onward) |
|---|---|---|
| Periods | 73 | 41 |
| CAGR | 13.30% | 15.07% |
| Sharpe | 0.57 | 0.79 |
| Max drawdown | -34.21% | -12.44% |

Out-of-sample beats in-sample. The test window is also the calmest stretch in
the sample, so read this as an absence of evidence for overfitting rather than
as evidence the strategy improved.

### Factor attribution

Period excess returns regressed on Fama-French five factors plus momentum,
factor returns compounded over each holding window.

| | coefficient | std error | t |
|---|---|---|---|
| alpha (annualised) | 6.89% | 2.97% | 2.32 |
| Mkt-RF | 0.540 | 0.093 | 5.78 |
| SMB | 0.188 | 0.154 | 1.22 |
| HML | 0.325 | 0.140 | 2.31 |
| RMW | -0.245 | 0.170 | -1.44 |
| CMA | -0.067 | 0.223 | -0.30 |
| Mom | 0.329 | 0.086 | 3.84 |

R-squared 0.428 over 115 periods.

The momentum loading is expected and is not a result. Alpha of 6.89% at t=2.32
is a result, and a marginal one: p is around 0.02, 48 parameter configurations
were examined along the way, and no multiple-comparison correction has been
applied. Treat it as suggestive.

The positive HML loading is the odd number here. Momentum usually loads
negatively on value, since past winners are rarely cheap. A loading of 0.325
with t=2.31 in the other direction suggests the trend screens are pulling in
names that look more like value than a plain momentum book would hold. I have
not chased this down.

### Volatility targeting, and why it failed

Scaling each period by `target_vol / trailing realised volatility` is a
well-documented way to improve risk-adjusted returns (Moreira and Muir, 2017).
It does not work here, and the reason is specific.

| | Unlevered | Period estimator | Daily estimator |
|---|---|---|---|
| CAGR | 12.63% | 12.76% | 10.89% |
| Annualised vol | 16.86% | 21.01% | 16.46% |
| Sharpe | 0.55 | 0.48 | 0.47 |
| Max drawdown | -34.21% | -31.28% | -37.91% |
| Median leverage | — | 1.00 | 1.14 |

Targeting 15% volatility produced 21%. That is worth sitting with: the
mechanism did the opposite of its purpose.

The first attempt estimated volatility from the trailing 60 daily returns of
the selected basket. That number is far smaller than the dispersion of actual
55-day period returns, so leverage sat above 1 most of the time and the run
became "borrow money, pay financing, reduce nothing."

Fixing the estimator to use the strategy's own trailing period returns removed
the upward bias — median leverage landed at exactly 1.00 — and volatility still
rose. The reason is in the return series:

```
autocorrelation of |period return|:  -0.229
autocorrelation of period return^2:  -0.125
```

Volatility clustering is the assumption the whole technique rests on. Here the
autocorrelation is not merely absent, it is negative: a large period tends to be
followed by a small one. Trailing volatility was an actively misleading
predictor, so the strategy levered up going into loud periods and down going
into quiet ones. Multiplying returns by a factor that is wrong in that
direction adds variance.

Daily-rebalanced factor portfolios cluster strongly, which is why the technique
works there. A 20-name book rebalanced every 55 days does not.

Both attempts were made after seeing that the unlevered Sharpe of 0.55 was
lower than hoped. Neither uses future data, but that ordering is worth
disclosing. A third attempt would have been a search for a specification that
produced a better number rather than a test of an idea.

### What is not comparable

MTUM returns a Sharpe of 0.73 over this window, better than the strategy. The
ETF launched in 2013, so that number covers 11.6 years of the 24.9 tested, and
those particular years were unusually kind to momentum. The runner prints a
warning when a benchmark's coverage falls short of the strategy's. SPY is the
only benchmark here that spans the full sample.

## What this implementation does differently

The original coursework version had several problems that this one fixes:

- **Parameter selection.** The first version swept holding periods and reported
  the maximum Sharpe. The maximum of an in-sample grid is not a performance
  estimate. `parameter_sweep()` here returns the whole surface, so you can see
  whether the chosen parameters sit on a plateau or on an isolated spike, and
  `--split` reports train and test separately.
- **Position sizing.** The first version scaled returns by a Kelly fraction
  computed from the mean and variance of the *entire* return series, which is
  future information applied to past periods. Sizing is now flat.
- **Entry timing.** Signals are read at the close of day `t` and positions
  opened at the close of day `t+1` (`--entry-lag 1`). Same-bar entry is
  available for comparison but is not the default, because it assumes an
  execution you could not actually achieve.
- **Missing data.** Prices are not forward-filled before entry, so a name that
  stopped trading cannot be carried forward at a stale price.
- **Universe.** `build_universe.py` reconstructs point-in-time index membership,
  so delisted and removed companies stay selectable on the dates they were
  actually members. Running without `--membership` prints a survivorship-bias
  warning.

## Tests

`test_filtered_momentum.py` checks the machinery, not the strategy. The
important one is `test_no_lookahead`: it runs the backtest, randomly perturbs
every price after a cutoff date, re-runs, and asserts that every trade entered
before the cutoff is bit-for-bit identical. If any signal peeked at the future,
that test fails.

```
python test_filtered_momentum.py
```

## Layout

```
build_universe.py             point-in-time S&P 500 membership from Wikipedia
factor_analysis.py            Fama-French 5 + momentum attribution
filtered_momentum.py          signals, backtest, metrics, parameter sweep
run_backtest.py               CLI: full sample, control, benchmark, split, sweep
fetch_data.py                 price download (run locally, needs internet)
test_filtered_momentum.py     synthetic-data tests
```

## Known limitations

- Long-only. No short leg was tested, and adding one would likely deepen the
  drawdown rather than improve the Sharpe: the market beta of 0.54 and the
  R-squared of 0.428 imply residual volatility of 12.75%, so hedging out the
  market would give an information ratio of 0.54 against an unhedged Sharpe of
  0.55. There is no free risk-adjusted return in neutralising it.
- 115 non-overlapping periods gives a Sharpe standard error of 0.22. Most of
  the comparisons in this README are inside that error bar. The attributions
  that are not — the drawdown difference, the leverage mechanics — are the ones
  worth leaning on.
- Costs are a flat 30 bp per position per rebalance. No bid-ask spread, market
  impact, or borrow modelling.
- Parameters were chosen from the literature rather than optimised, but they
  were chosen with the full sample visible. The sweep exists so a reader can
  see the surface rather than trust that choice.
- Yahoo drops price history for many acquired companies, so the point-in-time
  universe is better than a current-constituents snapshot without being
  complete. Coverage of removed names thins in the earlier years.
- Alpha of 6.89% carries t=2.32 across 115 periods, with 48 parameter
  configurations examined and no multiple-comparison correction. Suggestive,
  not established.

## References

Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling
losers. *Journal of Finance*, 48(1), 65–91.

Faber, M. (2007). A quantitative approach to tactical asset allocation.
*Journal of Wealth Management*, 9(4), 69–79.

Grinblatt, M., & Moskowitz, T. J. (2004). Predicting stock price movements from
past returns. *Review of Financial Studies*, 17(4), 1023–1054.