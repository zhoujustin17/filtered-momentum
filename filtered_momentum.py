"""
Filtered Momentum: a momentum strategy with volatility ranking, SMA trend
confirmation, and a persistence filter.

Implements the methodology described in "Filtered Momentum: A Refined Momentum
Strategy with Risk-Adjusted Parameters".

Signal construction at rebalance date t, using only data available at t:

    log return      R_s      = ln(P_s / P_{s-1})
    cumulative      CR_{t,L} = sum of R_s over the last L days
    volatility      sig_{t,L}= sqrt(252) * std(R_s over the last L days)
    score           S_t      = CR_{t,L} / sig_{t,L}
    trend filter    P_t > SMA_200(t)
    persistence     share of the last L days with R_s > 0, must exceed 0.60

The top `n_holdings` names by score among those passing both filters are held
for `holding` trading days, equally weighted, with `cost` charged per position
per rebalance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# signals
# --------------------------------------------------------------------------

def compute_signals(
    prices: pd.DataFrame,
    lookback: int = 60,
    sma_window: int = 200,
) -> dict[str, pd.DataFrame]:
    """Compute the momentum score and both filter inputs.

    Every value at row t uses only prices at or before t, so a signal read at
    date t contains no information from after t.

    Parameters
    ----------
    prices : DataFrame
        Adjusted close prices. Index must be a sorted DatetimeIndex, one column
        per ticker. Missing values are permitted (not-yet-listed or delisted
        names) and propagate to NaN signals rather than being filled.
    """
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be sorted ascending")

    log_ret = np.log(prices).diff()

    cum_ret = log_ret.rolling(lookback, min_periods=lookback).sum()
    vol = log_ret.rolling(lookback, min_periods=lookback).std() * np.sqrt(TRADING_DAYS)
    sma = prices.rolling(sma_window, min_periods=sma_window).mean()

    # Share of days with a positive return. Days with no observation must not
    # be silently counted as non-positive, so mask them back to NaN first.
    positive = log_ret.gt(0).where(log_ret.notna())
    persistence = positive.rolling(lookback, min_periods=lookback).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        score = cum_ret / vol.replace(0.0, np.nan)

    return {
        "score": score,
        "cum_ret": cum_ret,
        "vol": vol,
        "sma": sma,
        "persistence": persistence,
    }


def select_holdings(
    signals: dict[str, pd.DataFrame],
    prices: pd.DataFrame,
    t: pd.Timestamp,
    n_holdings: int = 5,
    persistence_min: float = 0.60,
    eligible: pd.Series | None = None,
) -> pd.Index:
    """Return the tickers selected at date `t`.

    `eligible` is an optional boolean Series (indexed by ticker) restricting the
    universe to index members as of `t`.
    """
    score = signals["score"].loc[t]
    sma = signals["sma"].loc[t]
    persistence = signals["persistence"].loc[t]
    px = prices.loc[t]

    passes = (
        score.notna()
        & px.notna()
        & sma.notna()
        & persistence.notna()
        & (px > sma)
        & (persistence > persistence_min)
    )
    if eligible is not None:
        passes &= eligible.reindex(passes.index).fillna(False).astype(bool)

    return score[passes].nlargest(n_holdings).index


# --------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------

@dataclass
class BacktestResult:
    period_returns: pd.Series          # net return per rebalance period
    trades: pd.DataFrame               # one row per position held
    equity: pd.Series                  # growth of 1.0, indexed by exit date
    periods: pd.DataFrame = field(default_factory=pd.DataFrame)  # window per period
    params: dict = field(default_factory=dict)

    @property
    def n_periods(self) -> int:
        return len(self.period_returns)


def run_backtest(
    prices: pd.DataFrame,
    lookback: int = 60,
    holding: int = 55,
    n_holdings: int = 5,
    sma_window: int = 200,
    persistence_min: float = 0.60,
    cost: float = 0.003,
    entry_lag: int = 1,
    membership: pd.DataFrame | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    use_filters: bool = True,
    target_vol: float | None = None,
    vol_window: int = 60,
    vol_estimator: str = "period",
    vol_periods: int = 8,
    max_leverage: float = 2.0,
    financing_rate: float = 0.0,
) -> BacktestResult:
    """Run the filtered momentum backtest.

    Parameters
    ----------
    target_vol : float, optional
        Annualised volatility target, e.g. 0.15 for 15%. Each period is scaled
        by target_vol / trailing realised volatility, capped at `max_leverage`.
        Transaction costs scale with the levered notional, and leverage above 1
        is charged `financing_rate` on the borrowed portion.
    vol_estimator : {"period", "daily"}
        Which volatility to target.

        "period" (default) uses the standard deviation of the strategy's own
        last `vol_periods` completed unlevered period returns, annualised by
        sqrt(252 / holding). This is the quantity the Sharpe ratio is actually
        computed from, so targeting it is what makes realised volatility land
        near the target.

        "daily" uses the trailing `vol_window` daily returns of the selected
        equal-weighted basket. This systematically understates the risk that a
        55-day holding period carries — holdings turn over and momentum books
        gap — so target/realised sits above 1 most of the time and the result
        is leverage without volatility reduction. Kept for comparison because
        the failure is instructive.

        Both use only information available at the signal date. Neither is a
        lookahead, but choosing to add this after seeing the unlevered result
        is a decision worth disclosing when reporting it.
    use_filters : bool
        True runs the full strategy. False keeps the volatility-adjusted score
        but drops the SMA and persistence screens, which isolates how much of
        the result comes from the ranking versus the filters. Comparing all
        three — full, score-only, and the unfiltered control — tells you which
        component is responsible for a change in performance.
    entry_lag : int
        Trading days between reading the signal and entering the position.
        1 (the default) means the signal is read at the close of day t and the
        position is opened at the close of day t+1, which is the assumption a
        live implementation could actually meet. 0 assumes you transact at the
        same close that produced the signal; it is optimistic and should only
        be used to reproduce a same-bar-entry result.
    membership : DataFrame, optional
        Boolean, same shape as `prices`. True where a ticker was an index
        member on that date. Omitting it means the backtest runs on whatever
        tickers are in `prices` for their whole history, which introduces
        survivorship bias if that list was drawn from a recent index snapshot.
    cost : float
        Round-trip transaction cost charged per position per rebalance, as a
        fraction. 0.003 = 30 bps.
    """
    if entry_lag < 0:
        raise ValueError("entry_lag must be >= 0")

    signals = compute_signals(prices, lookback=lookback, sma_window=sma_window)
    if not use_filters:
        # Keep the CR/sigma ranking, drop both screens.
        signals = dict(signals)
        signals["sma"] = pd.DataFrame(-np.inf, index=prices.index, columns=prices.columns)
        signals["persistence"] = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
        persistence_min = 0.0
    dates = prices.index

    # First date on which every signal is defined for at least one name.
    warmup = max(lookback, sma_window) if use_filters else lookback
    first_valid = warmup
    if start is not None:
        start = pd.Timestamp(start)
        first_valid = max(first_valid, int(dates.searchsorted(start, side="left")))
    last_allowed = len(dates) - 1
    if end is not None:
        end = pd.Timestamp(end)
        last_allowed = min(last_allowed, int(dates.searchsorted(end, side="right")) - 1)

    records: list[dict] = []
    period_returns: list[float] = []
    period_dates: list[pd.Timestamp] = []
    windows: list[dict] = []
    unlevered_history: list[float] = []   # drives the "period" vol estimate

    step = holding
    i = first_valid
    while True:
        entry_i = i + entry_lag
        exit_i = entry_i + holding
        if exit_i > last_allowed:
            break

        signal_date = dates[i]
        entry_date = dates[entry_i]
        exit_date = dates[exit_i]

        eligible = None
        if membership is not None:
            eligible = membership.loc[signal_date].astype(bool)

        picks = select_holdings(
            signals,
            prices,
            signal_date,
            n_holdings=n_holdings,
            persistence_min=persistence_min,
            eligible=eligible,
        )

        if len(picks) == 0:
            # No name passes the filters: hold cash for the period.
            period_returns.append(0.0)
            period_dates.append(exit_date)
            unlevered_history.append(0.0)
            windows.append({"signal_date": signal_date, "entry_date": entry_date,
                            "exit_date": exit_date, "n_selected": 0, "leverage": 0.0})
            i += step
            continue

        entry_px = prices.loc[entry_date, picks]
        exit_px = prices.loc[exit_date, picks]

        # A name that stops pricing mid-hold is marked at its last observation
        # rather than forward-filled from before entry.
        window = prices.loc[entry_date:exit_date, picks]
        exit_px = exit_px.fillna(window.ffill().iloc[-1])

        valid = entry_px.notna() & exit_px.notna() & (entry_px > 0)
        if not valid.any():
            period_returns.append(0.0)
            period_dates.append(exit_date)
            unlevered_history.append(0.0)
            windows.append({"signal_date": signal_date, "entry_date": entry_date,
                            "exit_date": exit_date, "n_selected": 0, "leverage": 0.0})
            i += step
            continue

        gross = (exit_px[valid] / entry_px[valid]) - 1.0
        net = gross - cost

        unlevered = float(net.mean())
        leverage = 1.0
        if target_vol is not None:
            realised = np.nan
            if vol_estimator == "period":
                # Volatility of the strategy's own completed period returns,
                # annualised the same way summarize() does.
                past = unlevered_history[-vol_periods:]
                if len(past) >= max(3, vol_periods // 2):
                    realised = float(
                        np.std(past, ddof=1) * np.sqrt(TRADING_DAYS / holding)
                    )
            elif vol_estimator == "daily":
                hist = prices.loc[:signal_date, gross.index].tail(vol_window + 1)
                basket = np.log(hist).diff().mean(axis=1).dropna()
                if len(basket) > 2:
                    realised = float(basket.std(ddof=1) * np.sqrt(TRADING_DAYS))
            else:
                raise ValueError("vol_estimator must be 'period' or 'daily'")
            if np.isfinite(realised) and realised > 0:
                leverage = float(np.clip(target_vol / realised, 0.0, max_leverage))
        unlevered_history.append(unlevered)

        for ticker, g, n in zip(gross.index, gross.values, net.values):
            records.append(
                {
                    "signal_date": signal_date,
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "ticker": ticker,
                    "gross_return": g,
                    "net_return": n,
                }
            )

        period_ret = leverage * unlevered
        if leverage > 1.0 and financing_rate:
            period_ret -= (leverage - 1.0) * financing_rate * holding / TRADING_DAYS

        period_returns.append(period_ret)
        period_dates.append(exit_date)
        windows.append({"signal_date": signal_date, "entry_date": entry_date,
                        "exit_date": exit_date, "n_selected": int(valid.sum()),
                        "leverage": leverage})
        i += step

    pr = pd.Series(period_returns, index=pd.DatetimeIndex(period_dates), name="period_return")
    equity = (1.0 + pr).cumprod()

    return BacktestResult(
        period_returns=pr,
        trades=pd.DataFrame.from_records(records),
        equity=equity,
        periods=pd.DataFrame.from_records(windows),
        params={
            "lookback": lookback,
            "holding": holding,
            "n_holdings": n_holdings,
            "sma_window": sma_window,
            "persistence_min": persistence_min,
            "cost": cost,
            "entry_lag": entry_lag,
            "use_filters": use_filters,
            "target_vol": target_vol,
            "vol_estimator": vol_estimator if target_vol else None,
            "max_leverage": max_leverage,
            "point_in_time_universe": membership is not None,
        },
    )


def run_unfiltered_baseline(prices: pd.DataFrame, **kwargs) -> BacktestResult:
    """Plain momentum control: rank on cumulative return only, no filters.

    This is the comparison that shows whether the filters add anything. Same
    lookback, holding period, cost, and universe as the filtered run.
    """
    kwargs = dict(kwargs)
    kwargs["sma_window"] = 1              # P_t > SMA_1(t) = P_t is never true...
    # ...so instead disable both filters explicitly by scoring on raw momentum.
    lookback = kwargs.get("lookback", 60)
    holding = kwargs.get("holding", 55)
    n_holdings = kwargs.get("n_holdings", 5)
    cost = kwargs.get("cost", 0.003)
    entry_lag = kwargs.get("entry_lag", 1)
    membership = kwargs.get("membership")
    start, end = kwargs.get("start"), kwargs.get("end")

    log_ret = np.log(prices).diff()
    cum_ret = log_ret.rolling(lookback, min_periods=lookback).sum()

    signals = {
        "score": cum_ret,
        "sma": pd.DataFrame(-np.inf, index=prices.index, columns=prices.columns),
        "persistence": pd.DataFrame(1.0, index=prices.index, columns=prices.columns),
    }

    dates = prices.index
    first_valid = lookback
    if start is not None:
        first_valid = max(first_valid, int(dates.searchsorted(pd.Timestamp(start), side="left")))
    last_allowed = len(dates) - 1
    if end is not None:
        last_allowed = min(last_allowed, int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1)

    period_returns, period_dates = [], []
    i = first_valid
    while True:
        entry_i, exit_i = i + entry_lag, i + entry_lag + holding
        if exit_i > last_allowed:
            break
        sd, ed, xd = dates[i], dates[entry_i], dates[exit_i]
        eligible = membership.loc[sd].astype(bool) if membership is not None else None
        picks = select_holdings(
            signals, prices, sd, n_holdings=n_holdings,
            persistence_min=0.0, eligible=eligible,
        )
        if len(picks) == 0:
            period_returns.append(0.0)
            period_dates.append(xd)
            i += holding
            continue
        entry_px, exit_px = prices.loc[ed, picks], prices.loc[xd, picks]
        valid = entry_px.notna() & exit_px.notna() & (entry_px > 0)
        r = ((exit_px[valid] / entry_px[valid]) - 1.0 - cost).mean() if valid.any() else 0.0
        period_returns.append(float(r))
        period_dates.append(xd)
        i += holding

    pr = pd.Series(period_returns, index=pd.DatetimeIndex(period_dates), name="period_return")
    return BacktestResult(
        period_returns=pr,
        trades=pd.DataFrame(),
        equity=(1.0 + pr).cumprod(),
        params={"baseline": True, "lookback": lookback, "holding": holding},
    )


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def summarize(
    result: BacktestResult,
    risk_free_rate: float = 0.04,
    holding: int | None = None,
) -> dict[str, float]:
    """Performance summary for a set of non-overlapping period returns."""
    pr = result.period_returns
    if len(pr) == 0:
        return {}

    holding = holding or result.params.get("holding", 55)
    periods_per_year = TRADING_DAYS / holding

    arith_annual = pr.mean() * periods_per_year
    annual_vol = pr.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = (arith_annual - risk_free_rate) / annual_vol if annual_vol > 0 else np.nan

    equity = result.equity
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan

    running_max = equity.cummax()
    max_dd = float((equity / running_max - 1.0).min())

    wins = (pr > 0).sum()

    # Standard error of an annualised Sharpe under iid returns (Lo, 2002):
    #   SE ~= sqrt((1 + S^2 / 2) / T),  T in years.
    # Over a sample this short the error bar is wide enough that two strategies
    # differing by a few tenths of a Sharpe are not distinguishable. Report it
    # so the comparison is not read as more precise than it is.
    sharpe_se = (
        float(np.sqrt((1 + 0.5 * sharpe**2) / years))
        if years > 0 and np.isfinite(sharpe)
        else np.nan
    )

    return {
        "n_periods": int(len(pr)),
        "years": round(years, 2),
        "annualized_return_arithmetic": float(arith_annual),
        "cagr": float(cagr),
        "annualized_vol": float(annual_vol),
        "sharpe": float(sharpe),
        "sharpe_std_error": sharpe_se,
        "max_drawdown": max_dd,
        "hit_rate": float(wins / len(pr)),
        "total_growth_multiple": float(equity.iloc[-1]),
    }


def benchmark_summary(
    benchmark_prices: pd.Series,
    result: BacktestResult,
    risk_free_rate: float = 0.04,
) -> dict[str, float]:
    """Buy-and-hold benchmark over the same window, sampled on the same dates.

    Sampling the benchmark at the strategy's own rebalance dates makes the two
    Sharpe ratios comparable; comparing a daily-sampled benchmark Sharpe to a
    55-day-sampled strategy Sharpe is not a like-for-like comparison.
    """
    idx = result.equity.index
    px = benchmark_prices.reindex(idx).ffill()
    pr = px.pct_change().dropna()
    # An ETF that launched mid-sample (MTUM: 2013) only covers part of the
    # window. Its stats describe that shorter period, not the strategy's.

    holding = result.params.get("holding", 55)
    periods_per_year = TRADING_DAYS / holding

    arith_annual = pr.mean() * periods_per_year
    annual_vol = pr.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = (arith_annual - risk_free_rate) / annual_vol if annual_vol > 0 else np.nan

    equity = (1 + pr).cumprod()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    max_dd = float((equity / equity.cummax() - 1.0).min())
    sharpe_se = (
        float(np.sqrt((1 + 0.5 * sharpe**2) / years))
        if years > 0 and np.isfinite(sharpe)
        else np.nan
    )

    return {
        "years": round(years, 2),
        "annualized_return_arithmetic": float(arith_annual),
        "cagr": float(cagr),
        "annualized_vol": float(annual_vol),
        "sharpe": float(sharpe),
        "sharpe_std_error": sharpe_se,
        "max_drawdown": max_dd,
        "total_growth_multiple": float(equity.iloc[-1]),
    }


# --------------------------------------------------------------------------
# parameter sensitivity
# --------------------------------------------------------------------------

def parameter_sweep(
    prices: pd.DataFrame,
    lookbacks=(40, 60, 80, 120),
    holdings=(20, 35, 55, 70),
    n_holdings_list=(5,),
    **kwargs,
) -> pd.DataFrame:
    """Sharpe across a grid of lookback and holding periods.

    Report this whole surface, not its maximum. The maximum of an in-sample
    grid is not an estimate of out-of-sample performance; the point of the grid
    is to show whether results are stable in the neighbourhood of the chosen
    parameters or whether they sit on an isolated spike.
    """
    kwargs.pop("n_holdings", None)
    rows = []
    for lb in lookbacks:
        for h in holdings:
            for n in n_holdings_list:
                res = run_backtest(prices, lookback=lb, holding=h, n_holdings=n, **kwargs)
                stats = summarize(res, holding=h)
                rows.append(
                    {
                        "lookback": lb,
                        "holding": h,
                        "n_holdings": n,
                        "sharpe": stats.get("sharpe", np.nan),
                        "sharpe_se": stats.get("sharpe_std_error", np.nan),
                        "cagr": stats.get("cagr", np.nan),
                        "max_drawdown": stats.get("max_drawdown", np.nan),
                        "n_periods": stats.get("n_periods", 0),
                    }
                )
    df = pd.DataFrame(rows)
    if len(n_holdings_list) == 1:
        df = df.drop(columns=["n_holdings"])
    return df


def split_sample(
    prices: pd.DataFrame, split_date: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split prices into train and test, keeping enough history before the
    split date for the test run to warm up its own rolling windows."""
    split = pd.Timestamp(split_date)
    train = prices.loc[:split]
    test = prices.loc[split - pd.Timedelta(days=400):]
    return train, test