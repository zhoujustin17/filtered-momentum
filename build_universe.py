"""Build a ticker list and a point-in-time S&P 500 membership matrix.

    pip install pandas lxml
    python build_universe.py --start 2014-01-01 --end 2025-03-07

Writes:
    tickers.txt      every symbol that was in the index at any point in the
                     window — pass this to fetch_data.py
    membership.csv   dates x tickers, 1 where that symbol was an index member
                     on that date — pass this to run_backtest.py --membership

HOW IT WORKS
------------
Wikipedia publishes two tables: today's constituents, and a log of additions
and removals. Today's list is a fact; the log lets you roll it backwards. For
each change dated d, before d the added company was NOT a member and the
removed company WAS. Walking the log from newest to oldest reconstructs the
membership set on any earlier date.

WHAT THIS IS AND ISN'T
----------------------
This is a real improvement over running today's 503 tickers back ten years,
which quietly drops every company that failed or was removed and inflates
returns as a result.

It is still an approximation. Wikipedia's change log is titled "selected"
changes and is not guaranteed complete, ticker symbols get reused and renamed,
and companies that were acquired may no longer have downloadable price history
regardless of what the membership matrix says. If you have access to CRSP or
Compustat through the university, use that instead and keep this as a fallback.
Whichever you use, say which one in the README.
"""

import argparse
import re
from io import StringIO

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Wikipedia blocks generic Python user agents. Their policy asks for a
# descriptive string; substitute your own contact address.
DEFAULT_UA = (
    "filtered-momentum-backtest/1.0 "
    "(personal research project; https://github.com/zhoujustin17)"
)


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    """Wikipedia sometimes returns MultiIndex columns; flatten to plain names."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            " ".join(str(p) for p in col if "Unnamed" not in str(p)).strip()
            for col in df.columns
        ]
    return df


def _find_col(df: pd.DataFrame, *keywords: str) -> str | None:
    """First column whose name contains all keywords, case-insensitively."""
    for col in df.columns:
        name = str(col).lower()
        if all(k.lower() in name for k in keywords):
            return col
    return None


def to_yahoo(symbol: str) -> str:
    """BRK.B -> BRK-B. Yahoo uses a hyphen for share classes."""
    return str(symbol).strip().upper().replace(".", "-")


def _download(url: str, user_agent: str) -> str:
    """Fetch a page with a descriptive User-Agent.

    pandas.read_html(url) fetches via urllib, which identifies itself as
    "Python-urllib/3.x". Wikipedia returns 403 to that. Their user-agent policy
    asks for a descriptive string with a contact address, so pass --user-agent
    with your own email if you plan to run this regularly.
    """
    headers = {"User-Agent": user_agent, "Accept": "text/html"}
    try:
        import requests

        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        return resp.text
    except ImportError:
        import urllib.request

        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")


def load_wikipedia_tables(url: str = WIKI_URL, user_agent: str = DEFAULT_UA,
                          html_file: str | None = None):
    if html_file:
        with open(html_file, encoding="utf-8") as fh:
            html = fh.read()
    else:
        html = _download(url, user_agent)

    tables = pd.read_html(StringIO(html))

    current = None
    changes = None
    for raw in tables:
        t = _flatten(raw)
        if current is None and _find_col(t, "symbol") and _find_col(t, "security"):
            if _find_col(t, "added", "ticker") is None:
                current = t
                continue
        if changes is None and _find_col(t, "added", "ticker") and _find_col(t, "removed", "ticker"):
            changes = t

    if current is None:
        raise RuntimeError("could not find the constituents table; page layout may have changed")
    if changes is None:
        raise RuntimeError("could not find the changes table; page layout may have changed")

    return current, changes


def parse_changes(changes: pd.DataFrame) -> pd.DataFrame:
    date_col = _find_col(changes, "date")
    add_col = _find_col(changes, "added", "ticker")
    rem_col = _find_col(changes, "removed", "ticker")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(changes[date_col], errors="coerce"),
            "added": changes[add_col],
            "removed": changes[rem_col],
        }
    )
    out = out.dropna(subset=["date"])

    def clean(v):
        if pd.isna(v):
            return None
        s = re.sub(r"\[.*?\]", "", str(v)).strip()
        return to_yahoo(s) if s and s.lower() != "nan" else None

    out["added"] = out["added"].map(clean)
    out["removed"] = out["removed"].map(clean)
    return out.sort_values("date", ascending=False).reset_index(drop=True)


def _sym(value) -> str | None:
    """Normalise a cell to a symbol or None.

    Note: pandas' string dtype turns None into NaN, and float('nan') is truthy,
    so a bare `if value:` would let a NaN through into the universe.
    """
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    return s or None


def build_membership(
    current_members: set[str],
    changes: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Roll today's membership backwards through the change log."""
    dates = pd.bdate_range(start, end)
    members = set(current_members)

    # Walk dates newest to oldest, applying each change in reverse as we pass it.
    changes = changes[changes["date"] <= end]
    snapshots: dict[pd.Timestamp, set[str]] = {}
    ci = 0
    change_rows = changes.to_dict("records")  # already sorted newest first

    for d in reversed(dates):
        while ci < len(change_rows) and change_rows[ci]["date"] > d:
            row = change_rows[ci]
            added, removed = _sym(row["added"]), _sym(row["removed"])
            if added:
                members.discard(added)   # wasn't a member before it was added
            if removed:
                members.add(removed)     # was a member before it was removed
            ci += 1
        snapshots[d] = set(members)

    all_tickers = sorted(set().union(*snapshots.values())) if snapshots else []
    matrix = pd.DataFrame(
        [[t in snapshots[d] for t in all_tickers] for d in dates],
        index=dates,
        columns=all_tickers,
    )
    return matrix.astype(int)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--tickers-out", default="tickers.txt")
    p.add_argument("--membership-out", default="membership.csv")
    p.add_argument("--url", default=WIKI_URL)
    p.add_argument("--user-agent", default=DEFAULT_UA,
                   help="descriptive UA string; add your email if running often")
    p.add_argument("--html-file", default=None,
                   help="parse a locally saved copy of the page instead of fetching")
    args = p.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.today().normalize()

    source = args.html_file or args.url
    print(f"reading {source}")
    try:
        current_tbl, changes_tbl = load_wikipedia_tables(
            args.url, user_agent=args.user_agent, html_file=args.html_file
        )
    except Exception as exc:
        raise SystemExit(
            f"could not read the constituents page: {exc}\n\n"
            "If this is an HTTP error, open the page in a browser, save it as\n"
            "  File > Save Page As > sp500.html\n"
            "and re-run with:  --html-file sp500.html"
        )

    sym_col = _find_col(current_tbl, "symbol")
    current_members = {to_yahoo(s) for s in current_tbl[sym_col].dropna()}
    print(f"current constituents: {len(current_members)}")

    changes = parse_changes(changes_tbl)
    in_window = changes[(changes["date"] >= start) & (changes["date"] <= end)]
    print(f"index changes in window: {len(in_window)}")

    matrix = build_membership(current_members, changes, start, end)
    matrix.to_csv(args.membership_out)

    tickers = list(matrix.columns)
    with open(args.tickers_out, "w") as fh:
        fh.write("\n".join(tickers) + "\n")

    counts = matrix.sum(axis=1)
    survivors = len(current_members & set(tickers))
    print(f"\nwrote {args.tickers_out}      {len(tickers)} symbols")
    print(f"wrote {args.membership_out}   {matrix.shape[0]} dates x {matrix.shape[1]} tickers")
    print(f"members on {matrix.index[0].date()}: {counts.iloc[0]}   "
          f"on {matrix.index[-1].date()}: {counts.iloc[-1]}")
    print(f"{len(tickers) - survivors} symbols were in the index during the window "
          f"but are not in it today — these are exactly the names a "
          f"survivorship-biased universe would have dropped.")


if __name__ == "__main__":
    main()