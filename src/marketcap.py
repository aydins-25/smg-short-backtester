"""
Estimate market cap for every stock on every day.

Free data has no clean history of shares outstanding, so we stitch it together:

1. SEC XBRL share counts from 10-Q / 10-K cover pages (US filers, quarterly).
   These are in the share count AT THAT TIME. We convert them to today's split
   basis so they match Yahoo's split-adjusted prices:
       adjusted shares = reported shares x (product of split ratios after that date)
   Example: 160M shares, then a 1-for-16 reverse split (ratio 0.0625) -> 10M.
2. For each day we use the latest SEC count on or before that day (if none yet,
   the earliest one after it).
3. Stocks with no SEC count (mostly foreign 20-F filers, many recent IPOs) fall
   back to Yahoo's share count history, which we only fetch for tickers that
   ever show up as a top gainer (thousands of calls otherwise).
4. Market cap = split-adjusted close x adjusted shares.

Known errors (written to the log so you can see their size):
- Between reports, share sales (ATMs, equity lines) are missed. For a diluting
  stock, the true share count is HIGHER than our estimate, so market cap is
  understated. That makes the $25M filter slightly too strict, not too loose.
- Multi-class companies may only report one class -> market cap understated.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def filing_dates():
    """accession number -> filing date, from the cached SEC submissions files."""
    path = config.DATA / "accn_dates.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for p in (config.EDGAR / "submissions").glob("*.json"):
        r = json.loads(p.read_text())["filings"]["recent"]
        rows.append(pd.DataFrame({"accn": r["accessionNumber"], "filed": r["filingDate"]}))
    d = pd.concat(rows, ignore_index=True).drop_duplicates("accn")
    d["filed"] = pd.to_datetime(d["filed"])
    d.to_parquet(path)
    return d


def sec_shares(px):
    """
    SEC share counts converted to today's split basis, one row per (ticker, filed date).

    Important: a filing reports share counts ALREADY restated for any split that
    happened before the filing date (accounting rules require this). So the count
    is "as of" the FILING date for split purposes, not the period-end date. Using
    the period end double-counts splits (WFF came out 5x too small that way).
    """
    rows = []
    for p in sorted(config.EDGAR.glob("frame_CY*.json")):
        d = pd.DataFrame(json.loads(p.read_text())["data"])[["accn", "cik", "end", "val"]]
        rows.append(d)
    s = pd.concat(rows, ignore_index=True).drop_duplicates(["cik", "accn"])
    s = s.merge(filing_dates(), on="accn", how="left")
    s["end"] = pd.to_datetime(s["end"])
    # unknown filing date (older than the "recent" list): assume ~45 days after period end
    s["as_of"] = s["filed"].fillna(s["end"] + pd.Timedelta(days=45))
    s = s.rename(columns={"val": "shares"})

    tc = pd.read_parquet(config.DATA / "ticker_cik.parquet").dropna()
    tc["cik"] = tc["cik"].astype(int)
    u = pd.read_parquet(config.DATA / "universe.parquet")[["ticker", "yahoo"]]
    s = s.merge(tc, on="cik").merge(u, on="ticker")
    s = s.sort_values("as_of").drop_duplicates(["yahoo", "as_of"], keep="last")
    return to_current_basis(s, px)


def to_current_basis(s, px):
    """Multiply a dated share count by the split factor that applied after that date."""
    fac = px[["yahoo", "date", "split_factor_after"]].copy()
    fac["date"] = fac["date"].astype("datetime64[ns]")
    fac["yahoo"] = fac["yahoo"].astype(str)
    fac = fac.sort_values("date")
    s = s.copy()
    s["as_of"] = s["as_of"].astype("datetime64[ns]")
    s["yahoo"] = s["yahoo"].astype(str)
    s = s.sort_values("as_of")
    s = pd.merge_asof(s, fac, left_on="as_of", right_on="date", by="yahoo", direction="backward")
    # if the report date is before our price history begins, use the first factor we have
    first_fac = fac.groupby("yahoo")["split_factor_after"].first()
    s["split_factor_after"] = s["split_factor_after"].fillna(s["yahoo"].map(first_fac))
    s["adj_shares"] = s["shares"] * s["split_factor_after"]
    return s[["yahoo", "as_of", "shares", "adj_shares"]].dropna()


def yahoo_shares(tickers):
    """Yahoo share count history for a list of tickers (cached)."""
    path = config.DATA / "yahoo_shares.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["yahoo", "as_of", "shares"])
    done = set(have["yahoo"]) | set(_tried(path))
    todo = [t for t in tickers if t not in done]
    rows, tried = [], []
    for n, t in enumerate(todo):
        tried.append(t)
        try:
            s = yf.Ticker(t).get_shares_full(start=config.HISTORY_START)
        except Exception:
            s = None
        if s is not None and len(s):
            s = s[~s.index.duplicated(keep="last")]
            d = pd.DataFrame({"yahoo": t, "as_of": s.index.tz_localize(None).normalize(), "shares": s.values})
            rows.append(d)
        if n % 100 == 0:
            print(f"  yahoo shares {n}/{len(todo)}")
        time.sleep(0.3)
    if rows:
        have = pd.concat([have] + rows, ignore_index=True)
        have.to_parquet(path)
    pd.Series(sorted(set(_tried(path)) | set(tried))).to_frame("yahoo").to_parquet(path.with_suffix(".tried.parquet"))
    return have


def _tried(path):
    p = path.with_suffix(".tried.parquet")
    return list(pd.read_parquet(p)["yahoo"]) if p.exists() else []


def attach(f, candidate_tickers):
    """Add est_market_cap and mcap_source columns to the features frame."""
    px = f[["yahoo", "date", "split_factor_after"]]
    sec = sec_shares(px)
    sec["src"] = "SEC"

    # Yahoo history for candidates. Yahoo records the count at that time (not split-adjusted),
    # so we convert it to today's split basis the same way.
    yh = yahoo_shares(sorted(candidate_tickers))
    yh = yh[yh["yahoo"].isin(candidate_tickers)].copy()
    yh["as_of"] = pd.to_datetime(yh["as_of"])
    yh = to_current_basis(yh, px)
    yh["src"] = "Yahoo"

    # For each day, take the MOST RECENT count from either source (SEC wins ties).
    # Also keep each source's own estimate so we can flag big disagreements.
    allsh = pd.concat([yh, sec], ignore_index=True).sort_values("as_of", kind="stable")
    allsh = allsh.drop_duplicates(["yahoo", "as_of"], keep="last")   # SEC was added last -> wins ties

    f = f.copy()
    f["date"] = f["date"].astype("datetime64[ns]")
    f["yahoo"] = f["yahoo"].astype(str)
    f = f.sort_values("date").reset_index(drop=True)

    def asof(src, direction):
        src = src.copy()
        src["as_of"] = src["as_of"].astype("datetime64[ns]")
        src["yahoo"] = src["yahoo"].astype(str)
        src = src.sort_values("as_of").rename(columns={"as_of": "sh_date"})
        return pd.merge_asof(f[["yahoo", "date"]], src[["yahoo", "sh_date", "adj_shares", "src"]],
                             left_on="date", right_on="sh_date", by="yahoo", direction=direction)

    back, fwd = asof(allsh, "backward"), asof(allsh, "forward")
    use_back = back["adj_shares"].notna()
    f["adj_shares"] = back["adj_shares"].where(use_back, fwd["adj_shares"])
    f["mcap_source"] = back["src"].where(use_back, fwd["src"]).fillna("missing")
    sh_date = back["sh_date"].where(use_back, fwd["sh_date"])
    f["shares_age_days"] = (f["date"] - sh_date).dt.days   # negative = had to use a LATER report
    f["est_market_cap"] = f["close"] * f["adj_shares"]

    # Disagreement flag: SEC-only vs Yahoo-only estimate on the same day, more than 3x apart
    sec_b, yh_b = asof(sec, "backward"), asof(yh, "backward")
    ratio = sec_b["adj_shares"] / yh_b["adj_shares"]
    f["mcap_sec"] = f["close"] * sec_b["adj_shares"]
    f["mcap_yahoo"] = f["close"] * yh_b["adj_shares"]
    f["mcap_conflict"] = (ratio > 3) | (ratio < 1 / 3)
    return f.sort_values(["yahoo", "date"]).reset_index(drop=True)
