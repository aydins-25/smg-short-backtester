"""
Download daily prices for every stock in the universe from Yahoo (yfinance).

Yahoo's prices are SPLIT-ADJUSTED. That is right for returns and charts, but
SMG's $3 rule looks at the price that actually traded that day. After a
1-for-16 reverse split, Yahoo shows an old $0.70 print as $11.20. So we also
rebuild the real ("raw") traded price:
    raw price = adjusted price x (product of every split ratio AFTER that day)
Yahoo reports a 1-for-16 reverse split as ratio 0.0625, so 11.20 x 0.0625 = 0.70.

Downloads go in batches and each batch is cached, so a crash can resume.
Output: data/prices.parquet (one row per ticker per day) and data/splits.parquet
"""
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

BATCH = 100


def download_batch(tickers, start, end):
    df = yf.download(
        tickers, start=start, end=end, actions=True, auto_adjust=False,
        group_by="ticker", threads=True, progress=False,
    )
    rows = []
    for t in tickers:
        if t not in df.columns.get_level_values(0):
            continue
        d = df[t].dropna(subset=["Close"]).copy()
        if d.empty:
            continue
        d["yahoo"] = t
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows).reset_index().rename(columns=str.lower)
    out = out.rename(columns={"adj close": "adj_close", "stock splits": "split"})
    return out


def download_all(force=False):
    u = pd.read_parquet(config.DATA / "universe.parquet")
    tickers = sorted(u["yahoo"])
    end = (date.today() + timedelta(days=1)).isoformat()   # yfinance end date is exclusive
    cache = config.PRICES
    cache.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(tickers), BATCH):
        path = cache / f"batch_{i // BATCH:03d}.parquet"
        if path.exists() and not force:
            continue
        chunk = tickers[i:i + BATCH]
        for attempt in range(3):
            try:
                df = download_batch(chunk, config.HISTORY_START, end)
                break
            except Exception as e:  # Yahoo sometimes rate-limits; wait and retry
                print(f"  batch {i // BATCH} failed ({e}), retrying")
                time.sleep(20 * (attempt + 1))
        else:
            continue
        df.to_parquet(path)
        print(f"batch {i // BATCH + 1}/{-(-len(tickers) // BATCH)}: {df['yahoo'].nunique() if len(df) else 0}/{len(chunk)} tickers")
        time.sleep(1.5)


def download_delisted():
    """Stocks that delisted during the window but still have Yahoo data (see survivorship.py)."""
    path = config.DATA / "universe_delisted.parquet"
    if not path.exists():
        return
    end = (date.today() + timedelta(days=1)).isoformat()
    t = sorted(pd.read_parquet(path)["yahoo"])
    df = download_batch(t, config.HISTORY_START, end)
    df.to_parquet(config.PRICES / "batch_delisted.parquet")
    print(f"delisted: {df['yahoo'].nunique()}/{len(t)} tickers")


def combine():
    parts = [pd.read_parquet(p) for p in sorted(config.PRICES.glob("batch_*.parquet"))]
    p = pd.concat([x for x in parts if len(x)], ignore_index=True)
    p["date"] = pd.to_datetime(p["date"]).dt.tz_localize(None).dt.normalize()
    p = p.sort_values(["yahoo", "date"]).drop_duplicates(["yahoo", "date"])

    # split ratio per row (0 means no split that day)
    p["split"] = p["split"].fillna(0.0)
    ratio = p["split"].where(p["split"] > 0, 1.0)
    # product of split ratios strictly AFTER each day = reverse cumulative product, shifted
    after = (
        ratio[::-1].groupby(p["yahoo"][::-1]).cumprod()[::-1]   # includes today's split
        / ratio                                                 # remove today's
    )
    # On a split day Yahoo's row is already post-split, so today's split belongs to "after"
    # for the PREVIOUS day only. That is what dividing by today's ratio gives us.
    p["split_factor_after"] = after
    for c in ["open", "high", "low", "close"]:
        p[f"raw_{c}"] = p[c] * after
    p["raw_volume"] = p["volume"] / after   # volume is adjusted the opposite way

    splits = p.loc[p["split"] > 0, ["yahoo", "date", "split"]].reset_index(drop=True)
    splits.to_parquet(config.DATA / "splits.parquet")
    p = p.drop(columns=["split"]).reset_index(drop=True)
    p.to_parquet(config.DATA / "prices.parquet")
    return p, splits


if __name__ == "__main__":
    download_all()
    download_delisted()
    p, s = combine()
    print(f"{p['yahoo'].nunique()} tickers, {len(p):,} rows, {p['date'].min().date()} to {p['date'].max().date()}")
    print(f"{len(s)} splits, {(s['split'] < 1).sum()} of them reverse splits")
