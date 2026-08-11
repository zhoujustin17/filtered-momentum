"""Factor attribution: regress strategy returns on Fama-French factors.

The question this answers is the one a quant desk asks first: is there anything
here beyond exposure to factors you could buy in an ETF?

    period_excess = alpha + b1*MktRF + b2*SMB + b3*HML + b4*RMW + b5*CMA + b6*MOM + e

A momentum strategy is *supposed* to load on MOM. That is not the finding. The
finding is alpha: what is left after paying for those exposures. If alpha is
statistically indistinguishable from zero, the strategy is repackaged factor
beta, and saying so plainly is worth more than a Sharpe ratio.

Data comes from Ken French's library (free). The daily files are downloaded on
demand, or pass --factors-file to use a local copy.

Usage is via run_backtest.py --factors, or directly:

    from factor_analysis import load_factors, regress_on_factors
    factors = load_factors(start="2016-01-01")
    table = regress_on_factors(result, factors)
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF5_DAILY = "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_DAILY = "F-F_Momentum_Factor_daily_CSV.zip"

FACTOR_NAMES = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _download_zip_csv(filename: str, cache_dir: str = ".ff_cache") -> str:
    """Fetch a Ken French zip and return the CSV text inside it."""
    os.makedirs(cache_dir, exist_ok=True)
    cached = os.path.join(cache_dir, filename.replace(".zip", ".csv"))
    if os.path.exists(cached):
        with open(cached, encoding="latin-1") as fh:
            return fh.read()

    url = FRENCH_BASE + filename
    req = urllib.request.Request(
        url, headers={"User-Agent": "filtered-momentum-backtest/1.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        blob = resp.read()

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        text = zf.read(name).decode("latin-1")

    with open(cached, "w", encoding="latin-1") as fh:
        fh.write(text)
    return text


def _parse_french_csv(text: str) -> pd.DataFrame:
    """Parse a Ken French CSV.

    The files carry a prose header, then a block of YYYYMMDD rows, then
    sometimes annual data or copyright text. Keep only lines whose first field
    is exactly 8 digits.
    """
    rows, header = [], None
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        if header is None and not parts[0].replace("-", "").isdigit():
            if any(p in FACTOR_NAMES or p == "RF" for p in parts[1:]):
                header = parts[1:]
            continue
        if len(parts[0]) == 8 and parts[0].isdigit():
            rows.append(parts)

    if header is None or not rows:
        raise ValueError("could not parse Ken French CSV — format may have changed")

    width = min(len(header), len(rows[0]) - 1)
    df = pd.DataFrame(
        [r[1 : 1 + width] for r in rows],
        index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"),
        columns=header[:width],
    )
    df = df.apply(pd.to_numeric, errors="coerce") / 100.0  # files are in percent
    return df[~df.index.duplicated()].sort_index()


def load_factors(
    start: str | None = None,
    end: str | None = None,
    factors_file: str | None = None,
    momentum_file: str | None = None,
    cache_dir: str = ".ff_cache",
) -> pd.DataFrame:
    """Daily Fama-French 5 factors plus momentum, as decimals."""
    if factors_file:
        with open(factors_file, encoding="latin-1") as fh:
            ff5 = _parse_french_csv(fh.read())
    else:
        ff5 = _parse_french_csv(_download_zip_csv(FF5_DAILY, cache_dir))

    if momentum_file:
        with open(momentum_file, encoding="latin-1") as fh:
            mom = _parse_french_csv(fh.read())
    else:
        mom = _parse_french_csv(_download_zip_csv(MOM_DAILY, cache_dir))

    mom.columns = ["Mom" if c.lower().startswith("mom") else c for c in mom.columns]
    out = ff5.join(mom[["Mom"]], how="left")
    if start:
        out = out.loc[pd.Timestamp(start):]
    if end:
        out = out.loc[: pd.Timestamp(end)]
    return out


# --------------------------------------------------------------------------
# aggregation and regression
# --------------------------------------------------------------------------

def aggregate_to_periods(factors: pd.DataFrame, periods: pd.DataFrame) -> pd.DataFrame:
    """Compound daily factor returns over each holding window.

    Long-short spread factors (SMB, HML, RMW, CMA, Mom) are compounded as if
    they were self-financing portfolio returns, which is the usual convention
    for aggregating them over multi-day horizons. Over 55-day windows the
    difference from simple summation is small.
    """
    cols = [c for c in factors.columns if c != "RF"] + ["RF"]
    rows = []
    for _, w in periods.iterrows():
        window = factors.loc[w["entry_date"] : w["exit_date"], cols]
        if window.empty:
            rows.append({c: np.nan for c in cols})
            continue
        rows.append({c: float((1 + window[c].fillna(0)).prod() - 1) for c in cols})
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(periods["exit_date"]))
    return out


def _ols(y: np.ndarray, X: np.ndarray) -> dict:
    """Plain OLS with an intercept already in X. Returns coefs and t-stats."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    sigma2 = float(resid @ resid) / dof if dof > 0 else np.nan
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    tstat = beta / se
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan
    return {"beta": beta, "se": se, "t": tstat, "r2": r2, "n": n, "dof": dof}


def regress_on_factors(
    result,
    factors: pd.DataFrame,
    holding: int | None = None,
    include: list[str] | None = None,
) -> pd.DataFrame:
    """Regress period excess returns on aggregated factor returns."""
    if result.periods.empty:
        raise ValueError("BacktestResult has no period windows; re-run the backtest")

    holding = holding or result.params.get("holding", 55)
    periods_per_year = 252 / holding

    agg = aggregate_to_periods(factors, result.periods)
    include = include or [c for c in FACTOR_NAMES if c in agg.columns]

    strat = result.period_returns.copy()
    strat.index = pd.DatetimeIndex(result.periods["exit_date"])

    data = agg.join(strat.rename("strategy"), how="inner").dropna()
    if len(data) <= len(include) + 1:
        raise ValueError(
            f"only {len(data)} usable periods for {len(include)} factors — "
            "not enough observations to regress"
        )

    y = (data["strategy"] - data["RF"]).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(data))] + [data[f].to_numpy(dtype=float) for f in include])

    fit = _ols(y, X)
    names = ["alpha"] + include

    table = pd.DataFrame(
        {
            "coefficient": fit["beta"],
            "std_error": fit["se"],
            "t_stat": fit["t"],
        },
        index=names,
    )
    # Annualise the intercept so it reads as an annual alpha.
    table.loc["alpha", "coefficient"] *= periods_per_year
    table.loc["alpha", "std_error"] *= periods_per_year
    table.attrs["r2"] = fit["r2"]
    table.attrs["n_periods"] = fit["n"]
    return table


def format_regression(table: pd.DataFrame) -> str:
    lines = []
    lines.append(f"{'':<10}{'coef':>10}{'std err':>10}{'t':>8}")
    for name, row in table.iterrows():
        coef = f"{row['coefficient']:>10.2%}" if name == "alpha" else f"{row['coefficient']:>10.3f}"
        se = f"{row['std_error']:>10.2%}" if name == "alpha" else f"{row['std_error']:>10.3f}"
        lines.append(f"{name:<10}{coef}{se}{row['t_stat']:>8.2f}")
    lines.append(f"\nR-squared: {table.attrs.get('r2', float('nan')):.3f}   "
                 f"periods: {table.attrs.get('n_periods', 0)}")
    a_t = float(table.loc["alpha", "t_stat"])
    if abs(a_t) < 2:
        lines.append(
            "Alpha is not statistically distinguishable from zero (|t| < 2): the\n"
            "strategy's returns are explained by its factor exposures."
        )
    else:
        lines.append(
            "Alpha is statistically significant at conventional levels, though with\n"
            "this few periods that conclusion is fragile — check it on a longer sample."
        )
    return "\n".join(lines)