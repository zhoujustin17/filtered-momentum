"""Download adjusted close prices for a ticker list and a benchmark.

Run this locally — it needs internet access.

    pip install yfinance pandas
    python fetch_data.py --tickers tickers.txt --start 2014-01-01 --end 2025-03-07

`tickers.txt` is one symbol per line (build_universe.py writes it).

WHY THIS IS BATCHED
-------------------
Handing yfinance 700 symbols in one call spawns a thread per symbol. On most
machines that exhausts the DNS resolver and the socket pool, and the failures
come back looking like delistings:

    curl: (6) getaddrinfo() thread failed to start
    curl: (6) Could not resolve host: query2.finance.yahoo.com
    OperationalError('unable to open database file')

None of those mean the ticker is gone. They mean the machine ran out of
resources. This version downloads in small sequential batches, retries with
backoff, and saves partial progress so an interrupted run can resume.

A NOTE ON THE UNIVERSE
----------------------
Downloading today's S&P 500 constituents and running them back ten years is
survivorship-biased: it silently excludes every company that was in the index
and then failed, merged, or was removed. Use build_universe.py to get a
point-in-time membership matrix, and pass it to run_backtest.py via
--membership.

Genuinely delisted names will still fail here — Yahoo drops history for many
acquired companies. Those failures are real and are reported separately at the
end. If a large share of your removed-from-index names are unavailable, say so
in the README rather than letting the reader assume full coverage.
"""

import argparse
import os
import time

import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    raise SystemExit("pip install yfinance")


def _prepare_cache(cache_dir: str) -> None:
    """Point yfinance's timezone cache somewhere writable.

    The 'unable to open database file' errors come from yfinance failing to
    open its cache in the default location.
    """
    os.makedirs(cache_dir, exist_ok=True)
    for setter in ("set_tz_cache_location", "set_cache_location"):
        fn = getattr(yf, setter, None)
        if callable(fn):
            try:
                fn(cache_dir)
            except Exception:
                pass


def _extract_close(raw: pd.DataFrame, batch: list[str]) -> pd.DataFrame:
    """Pull the Close block out of a yfinance frame, single or multi ticker."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"]
        elif "Close" in raw.columns.get_level_values(-1):
            close = raw.xs("Close", axis=1, level=-1)
        else:
            return pd.DataFrame()
    else:
        if "Close" not in raw.columns:
            return pd.DataFrame()
        close = raw[["Close"]].copy()
        if len(batch) == 1:
            close.columns = batch
    return close.dropna(axis=1, how="all")


def download_batch(
    batch: list[str], start: str, end: str | None, retries: int, pause: float
) -> pd.DataFrame:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(
                batch,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=False,        # the whole point: no thread storm
                group_by="column",
            )
            close = _extract_close(raw, batch)
            if not close.empty:
                return close
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt < retries:
            wait = pause * (2 ** (attempt - 1))
            print(f"    retry {attempt}/{retries - 1} in {wait:.1f}s"
                  + (f" ({type(last_err).__name__})" if last_err else ""))
            time.sleep(wait)
    return pd.DataFrame()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", required=True, help="file with one ticker per line")
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--benchmark", default="SPY,MTUM",
                   help="comma-separated benchmark tickers")
    p.add_argument("--out", default="prices.csv")
    p.add_argument("--benchmark-out", default="benchmark.csv")
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--pause", type=float, default=1.0, help="seconds between batches")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--cache-dir", default=".yf_cache")
    p.add_argument("--resume", action="store_true",
                   help="keep tickers already present in --out and only fetch the rest")
    args = p.parse_args()

    _prepare_cache(args.cache_dir)

    with open(args.tickers) as fh:
        tickers = [line.strip() for line in fh if line.strip()]

    have = pd.DataFrame()
    if args.resume and os.path.exists(args.out):
        have = pd.read_csv(args.out, index_col=0, parse_dates=True)
        done = set(have.columns)
        tickers = [t for t in tickers if t not in done]
        print(f"resuming: {len(done)} already downloaded, {len(tickers)} to go")

    batches = [tickers[i:i + args.batch_size] for i in range(0, len(tickers), args.batch_size)]
    print(f"downloading {len(tickers)} tickers in {len(batches)} batches of "
          f"{args.batch_size}, from {args.start}")

    frames: list[pd.DataFrame] = [have] if not have.empty else []
    failed: list[str] = []

    for i, batch in enumerate(batches, 1):
        close = download_batch(batch, args.start, args.end, args.retries, args.pause)
        got = list(close.columns) if not close.empty else []
        missing = [t for t in batch if t not in got]
        if got:
            frames.append(close)
        failed.extend(missing)
        msg = f"  [{i}/{len(batches)}] {len(got)}/{len(batch)} ok"
        if missing:
            msg += f"  missing: {', '.join(missing[:6])}" + ("..." if len(missing) > 6 else "")
        print(msg, flush=True)

        # Save after every batch so an interrupted run is resumable.
        if frames:
            partial = pd.concat(frames, axis=1).sort_index()
            partial.loc[:, ~partial.columns.duplicated()].to_csv(args.out)
        if i < len(batches):
            time.sleep(args.pause)

    if not frames:
        raise SystemExit("no data downloaded at all — check your internet connection")

    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices.to_csv(args.out)

    coverage = prices.notna().sum() / len(prices)
    thin = coverage[coverage < 0.05].index.tolist()

    print(f"\nwrote {args.out}  shape={prices.shape}  "
          f"{prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"succeeded: {prices.shape[1]}   failed: {len(failed)}")
    if failed:
        print(f"failed tickers: {', '.join(sorted(failed)[:40])}"
              + ("..." if len(failed) > 40 else ""))
        print("Most of these should be genuinely delisted names. If common "
              "tickers (AAPL, MSFT) are in that list, it is still a rate-limit "
              "problem — re-run with:  --resume --batch-size 10 --pause 2")
    if thin:
        print(f"note: {len(thin)} tickers have under 5% coverage in the window")

    bench_tickers = [b.strip() for b in args.benchmark.split(",") if b.strip()]
    print(f"\ndownloading benchmarks: {', '.join(bench_tickers)}")
    bench = download_batch(bench_tickers, args.start, args.end, args.retries, args.pause)
    if bench.empty:
        raise SystemExit(f"could not download benchmarks {bench_tickers}")
    missing = [b for b in bench_tickers if b not in bench.columns]
    if missing:
        print(f"  note: no data for {', '.join(missing)}")
    bench.to_csv(args.benchmark_out)
    print(f"wrote {args.benchmark_out} with {list(bench.columns)}")


if __name__ == "__main__":
    main()