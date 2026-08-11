"""Run the filtered momentum backtest and print a full result set.

Usage:
    python run_backtest.py --prices spy503.csv --benchmark spy.csv
    python run_backtest.py --prices spy503.csv --membership membership.csv \
        --start 2016-01-04 --end 2025-03-07 --split 2020-12-31

`--prices` expects a CSV with dates in the first column and one column per
ticker of adjusted close prices. `--membership` is the same shape with 0/1
values marking index membership on each date.
"""

import argparse

import pandas as pd

from filtered_momentum import (
    run_backtest,
    run_unfiltered_baseline,
    summarize,
    benchmark_summary,
    parameter_sweep,
)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


def show(title: str, stats: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    if not stats:
        print("  (no periods)")
        return
    for k, v in stats.items():
        if isinstance(v, float):
            if k in {"annualized_return_arithmetic", "cagr", "annualized_vol",
                     "max_drawdown", "hit_rate"}:
                print(f"  {k:<32} {v:>8.2%}")
            else:
                print(f"  {k:<32} {v:>8.2f}")
        else:
            print(f"  {k:<32} {v:>8}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prices", required=True)
    p.add_argument("--benchmark", default=None, help="CSV with a single price column")
    p.add_argument("--membership", default=None)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--split", default=None, help="train/test split date")
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--holding", type=int, default=55)
    p.add_argument("--n-holdings", type=int, default=5)
    p.add_argument("--cost", type=float, default=0.003)
    p.add_argument("--entry-lag", type=int, default=1)
    p.add_argument("--rf", type=float, default=0.04)
    p.add_argument("--factors", action="store_true",
                   help="regress period returns on Fama-French 5 factors + momentum")
    p.add_argument("--factors-file", default=None, help="local FF5 daily CSV")
    p.add_argument("--momentum-file", default=None, help="local momentum daily CSV")
    p.add_argument("--target-vol", type=float, default=None,
                   help="annualised vol target, e.g. 0.15; omit to run unlevered")
    p.add_argument("--vol-window", type=int, default=60,
                   help="trailing days, used only by the 'daily' estimator")
    p.add_argument("--vol-estimator", default="period", choices=["period", "daily"])
    p.add_argument("--vol-periods", type=int, default=8,
                   help="past periods used by the 'period' estimator")
    p.add_argument("--max-leverage", type=float, default=2.0)
    p.add_argument("--financing-rate", type=float, default=0.03,
                   help="annual cost charged on the borrowed portion above 1x")
    p.add_argument("--sweep-n-holdings", default="5",
                   help="comma-separated portfolio sizes for the sensitivity grid")
    args = p.parse_args()

    prices = load(args.prices)
    membership = load(args.membership).astype(bool) if args.membership else None
    if membership is None:
        print("WARNING: no --membership file supplied. If the ticker list came "
              "from a recent index snapshot, these results carry survivorship bias.")

    common = dict(
        lookback=args.lookback,
        holding=args.holding,
        n_holdings=args.n_holdings,
        cost=args.cost,
        entry_lag=args.entry_lag,
        membership=membership,
        start=args.start,
        end=args.end,
    )

    result = run_backtest(prices, **common)
    show("Filtered momentum (full sample)", summarize(result, risk_free_rate=args.rf))

    if args.target_vol:
        for est in ("period", "daily"):
            vt = run_backtest(prices, **common, target_vol=args.target_vol,
                              vol_estimator=est, vol_window=args.vol_window,
                              vol_periods=args.vol_periods,
                              max_leverage=args.max_leverage,
                              financing_rate=args.financing_rate)
            show(f"Vol-targeted {args.target_vol:.0%}, '{est}' estimator "
                 f"(cap {args.max_leverage:g}x)",
                 summarize(vt, risk_free_rate=args.rf))
            lev = vt.periods["leverage"]
            held = lev[lev > 0]
            print(f"  leverage: median {held.median():.2f}  "
                  f"min {held.min():.2f}  max {held.max():.2f}  "
                  f"capped in {(held >= args.max_leverage - 1e-9).mean():.0%} of periods")

    score_only = run_backtest(prices, **common, use_filters=False)
    show("Vol-adjusted score, no SMA/persistence filters",
         summarize(score_only, risk_free_rate=args.rf))

    baseline = run_unfiltered_baseline(prices, **common)
    show("Unfiltered momentum control", summarize(baseline, holding=args.holding, risk_free_rate=args.rf))

    if args.benchmark:
        bench_df = load(args.benchmark)
        strat_years = summarize(result, risk_free_rate=args.rf).get("years", 0)
        for col in bench_df.columns:
            bstats = benchmark_summary(bench_df[col], result, risk_free_rate=args.rf)
            byears = bstats.get("years", 0)
            label = f"Buy-and-hold {col}"
            show(label, bstats)
            if strat_years and byears < strat_years * 0.9:
                print(f"  !! {col} covers only {byears:.1f} of the strategy's "
                      f"{strat_years:.1f} years — NOT a like-for-like comparison.")

    if args.split:
        train = run_backtest(prices, **{**common, "end": args.split})
        test = run_backtest(prices, **{**common, "start": args.split})
        show(f"Train (through {args.split})", summarize(train, risk_free_rate=args.rf))
        show(f"Test (after {args.split})", summarize(test, risk_free_rate=args.rf))

    if args.factors:
        from factor_analysis import load_factors, regress_on_factors, format_regression

        print("\nFactor attribution (FF5 + momentum)")
        print("-" * 54)
        try:
            factors = load_factors(
                start=args.start, end=args.end,
                factors_file=args.factors_file, momentum_file=args.momentum_file,
            )
            print(format_regression(regress_on_factors(result, factors)))
        except Exception as exc:  # noqa: BLE001
            print(f"  skipped: {exc}")

    print("\nParameter sensitivity (report the surface, not the max)")
    print("-" * 54)
    sweep_kwargs = {k: v for k, v in common.items() if k not in {"lookback", "holding"}}
    n_list = tuple(int(x) for x in args.sweep_n_holdings.split(","))
    grid = parameter_sweep(prices, n_holdings_list=n_list, **sweep_kwargs)
    print(grid.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))

    result.trades.to_csv("trades.csv", index=False)
    result.equity.to_csv("equity_curve.csv")
    print("\nwrote trades.csv and equity_curve.csv")


if __name__ == "__main__":
    main()