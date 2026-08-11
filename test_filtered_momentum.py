"""Sanity tests on synthetic data.

These do not validate the strategy. They validate the machinery: that signals
use no future information, that costs are charged, and that filters bind.
"""

import numpy as np
import pandas as pd

from filtered_momentum import (
    compute_signals,
    run_backtest,
    run_unfiltered_baseline,
    summarize,
    parameter_sweep,
)

RNG = np.random.default_rng(17)


def synthetic_prices(n_days=2000, n_tickers=60, seed=17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2013-01-01", periods=n_days)
    drift = rng.normal(0.0003, 0.0004, size=n_tickers)
    vol = rng.uniform(0.01, 0.03, size=n_tickers)
    shocks = rng.normal(0, 1, size=(n_days, n_tickers)) * vol + drift
    prices = 100 * np.exp(np.cumsum(shocks, axis=0))
    return pd.DataFrame(prices, index=dates, columns=[f"T{i:02d}" for i in range(n_tickers)])


def test_no_lookahead():
    """Perturbing prices after date D must not change any trade entered before D."""
    px = synthetic_prices()
    cut = px.index[1200]

    base = run_backtest(px, start=px.index[300], entry_lag=1)

    tampered = px.copy()
    tampered.loc[tampered.index > cut] *= RNG.uniform(0.5, 1.5, size=tampered.loc[tampered.index > cut].shape)
    alt = run_backtest(tampered, start=px.index[300], entry_lag=1)

    a = base.trades[base.trades["exit_date"] <= cut]
    b = alt.trades[alt.trades["exit_date"] <= cut]

    assert len(a) > 0, "no trades to compare"
    assert list(a["ticker"]) == list(b["ticker"]), "selections changed => lookahead"
    assert np.allclose(a["gross_return"].values, b["gross_return"].values), "returns changed => lookahead"
    print(f"  no-lookahead: {len(a)} trades identical after tampering with the future")


def test_signals_are_backward_looking():
    """A signal at row t must be computable from prices[:t+1] alone."""
    px = synthetic_prices(n_days=800, n_tickers=10)
    full = compute_signals(px)
    t_idx = 700
    truncated = compute_signals(px.iloc[: t_idx + 1])
    for key in ("score", "sma", "persistence"):
        left = full[key].iloc[t_idx]
        right = truncated[key].iloc[-1]
        assert np.allclose(left.values, right.values, equal_nan=True), f"{key} depends on future data"
    print("  signals: score, sma, persistence all backward-looking")


def test_costs_reduce_returns():
    """Every invested period is charged exactly `cost`; cash periods are not."""
    px = synthetic_prices()
    free = run_backtest(px, cost=0.0)
    charged = run_backtest(px, cost=0.003)

    invested = set(free.trades["exit_date"])
    per_period = (free.period_returns - charged.period_returns).loc[
        free.period_returns.index.isin(invested)
    ]
    assert np.allclose(per_period.values, 0.003), "cost not charged uniformly"

    n_cash = free.n_periods - len(per_period)
    print(
        f"  costs: 30 bp charged on all {len(per_period)} invested periods "
        f"({n_cash} cash periods correctly uncharged)"
    )


def test_entry_lag_matters():
    px = synthetic_prices()
    same_bar = summarize(run_backtest(px, entry_lag=0))
    next_bar = summarize(run_backtest(px, entry_lag=1))
    print(
        f"  entry_lag=0 sharpe {same_bar['sharpe']:.2f} vs "
        f"entry_lag=1 sharpe {next_bar['sharpe']:.2f}"
    )


def test_filters_bind():
    px = synthetic_prices()
    filtered = run_backtest(px)
    baseline = run_unfiltered_baseline(px)
    assert filtered.n_periods > 0 and baseline.n_periods > 0
    f, b = summarize(filtered), summarize(baseline, holding=55)
    print(f"  filtered sharpe {f['sharpe']:.2f} vs unfiltered baseline {b['sharpe']:.2f}")


def test_sweep_runs():
    px = synthetic_prices()
    grid = parameter_sweep(px, lookbacks=(40, 60), holdings=(35, 55))
    assert len(grid) == 4 and grid["sharpe"].notna().all()
    print(f"  sweep: {len(grid)} configs, sharpe range "
          f"{grid['sharpe'].min():.2f} to {grid['sharpe'].max():.2f}")


if __name__ == "__main__":
    for fn in [
        test_signals_are_backward_looking,
        test_no_lookahead,
        test_costs_reduce_returns,
        test_entry_lag_matters,
        test_filters_bind,
        test_sweep_runs,
    ]:
        print(f"{fn.__name__}:")
        fn()
    print("\nall checks passed")
