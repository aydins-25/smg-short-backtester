"""
Hourly bars from Yahoo, used to rebuild what you could actually see at ~2:30 PM Central
(3:30 PM New York), when you place orders. Orders then fill at the 3 PM Central close.

Yahoo keeps hourly bars for about 2 years. Bars start at 9:30, 10:30, ... 15:30 New York.
The "snapshot" = everything through the end of the 14:30 bar (i.e. through 3:30 PM NY).

Only tickers that touched +10% intraday at some point in the window are downloaded.
Output: data/snapshots.parquet, one row per (yahoo ticker, date):
  snap_price, snap_high, snap_low, snap_volume
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

CACHE = config.DATA / "hourly"
SNAP_BAR = "14:30"     # New York time of the last bar you can see by 2:30 PM Central
BATCH = 40


def tickers_needed(f):
    w = f[(f["date"] >= config.BACKTEST_START) & (f["high"] / f["prev_close"] - 1 >= config.MIN_GAIN_PCT)]
    return sorted(set(w["yahoo"]))


def download(tickers, start):
    CACHE.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(tickers), BATCH):
        path = CACHE / f"h_{i // BATCH:04d}.parquet"
        if path.exists():
            continue
        chunk = tickers[i:i + BATCH]
        for attempt in range(3):
            try:
                d = yf.download(chunk, start=start, interval="1h", auto_adjust=False, prepost=False,
                                group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:
                print(f"  retry {i // BATCH}: {e}")
                time.sleep(20 * (attempt + 1))
        else:
            continue
        rows = []
        for t in chunk:
            if t not in d.columns.get_level_values(0):
                continue
            x = d[t].dropna(subset=["Close"]).copy()
            if x.empty:
                continue
            x.index = x.index.tz_convert("America/New_York").tz_localize(None)
            x = x.reset_index().rename(columns={"Datetime": "ts", "index": "ts"})
            x["yahoo"] = t
            rows.append(x[["yahoo", "ts", "Open", "High", "Low", "Close", "Volume"]])
        out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        out.to_parquet(path)
        print(f"hourly batch {i // BATCH + 1}/{-(-len(tickers) // BATCH)}", flush=True)
        time.sleep(1)


def snapshots():
    parts = [pd.read_parquet(p) for p in sorted(CACHE.glob("h_*.parquet"))]
    h = pd.concat([p for p in parts if len(p)], ignore_index=True)
    h["date"] = h["ts"].dt.normalize()
    h["bar"] = h["ts"].dt.strftime("%H:%M")
    seen = h[h["bar"] <= SNAP_BAR]                     # bars finished by 3:30 PM New York
    g = seen.sort_values("ts").groupby(["yahoo", "date"])
    s = pd.DataFrame({
        "snap_price": g["Close"].last(),
        "snap_high": g["High"].max(),
        "snap_low": g["Low"].min(),
        "snap_volume": g["Volume"].sum(),
        "snap_last_bar": g["bar"].last(),
    }).reset_index()
    # a day only counts if the 14:30 bar exists (otherwise the snapshot is from earlier, e.g. a halt)
    s["snap_complete"] = s["snap_last_bar"] == SNAP_BAR
    s.to_parquet(config.DATA / "snapshots.parquet")
    return s


if __name__ == "__main__":
    f = pd.read_parquet(config.DATA / "features.parquet", columns=["yahoo", "date", "high", "prev_close"])
    t = tickers_needed(f)
    print(f"tickers to download: {len(t)}", flush=True)
    download(t, start="2025-09-25")
    s = snapshots()
    print(f"snapshots: {len(s):,} rows, {s['snap_complete'].mean():.0%} complete")
