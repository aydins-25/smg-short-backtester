"""
Backtest LONG setups (and the V3 short, as a sanity check) on ~14 months of daily bars.

Every signal is read at the close and filled at that close (SMG fills market orders at the close),
then exited at the close h trading days later. Only SMG-tradable names: Nasdaq/NYSE common stock,
previous close and entry >= $3, 30-day average volume >= 100k shares.

Limits (read before trusting a number):
- Daily bars only, so "fade" is measured at the close, not at 2:30 PM like the live scanner.
- Universe is today's listings: stocks that delisted since are missing (survivorship bias,
  which flatters longs and hurts shorts a little).
- No market cap history, so the $25M SMG floor is approximated by price and volume filters.

    python backtest_long.py           -> output/backtest/long_results.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config
from run_scan import load_universe

START = "2025-08-01"
OOS = pd.Timestamp(config.OUT_OF_SAMPLE_START)
HOLDS = (1, 3, 5)


def download(tickers):
    frames = []
    for i in range(0, len(tickers), 200):
        chunk = tickers[i:i + 200]
        d = yf.download(chunk, start=START, interval="1d", auto_adjust=True, group_by="ticker",
                        threads=True, progress=False)
        for t in chunk:
            if t not in d.columns.get_level_values(0):
                continue
            x = d[t].dropna(subset=["Close"])
            if len(x) < 60:
                continue
            x = x[["Open", "High", "Low", "Close", "Volume"]].copy()
            x.columns = ["o", "h", "l", "c", "v"]
            x["yahoo"] = t
            frames.append(x)
        print(f"  downloaded {min(i + 200, len(tickers))}/{len(tickers)}", flush=True)
    df = pd.concat(frames)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.rename_axis("date").reset_index()


def features(df):
    df = df.sort_values(["yahoo", "date"])
    g = df.groupby("yahoo", group_keys=False)
    df["pc"] = g["c"].shift(1)
    df["gain"] = df["c"] / df["pc"] - 1
    df["vavg30"] = g["v"].transform(lambda s: s.shift(1).rolling(30, min_periods=20).mean())
    df["vol_ratio"] = df["v"] / df["vavg30"]
    df["vol20"] = g["gain"].transform(lambda s: s.abs().shift(1).rolling(20, min_periods=11).mean())
    run = df["h"] - df["pc"]
    df["fade"] = np.where(run > 0, (df["h"] - df["c"]) / run, np.nan)
    rng = df["h"] - df["l"]
    df["close_pos"] = np.where(rng > 0, (df["c"] - df["l"]) / rng, 0.5)
    df["hi250"] = g["h"].transform(lambda s: s.shift(1).rolling(250, min_periods=120).max())
    df["run5"] = df["pc"] / g["c"].shift(6) - 1
    for h in HOLDS:
        df[f"fwd{h}"] = g["c"].shift(-h) / df["c"] - 1
    return df


def tradable(df):
    return (df["pc"] >= 3) & (df["c"] >= 3) & (df["vavg30"] >= 100_000)


SETUPS = {
    # name: (side, rule)
    "LONG runner: up 10%+, closes in top 10% of range, vol 3x+":
        ("long", lambda d: (d["gain"] >= 0.10) & (d["close_pos"] >= 0.90) & (d["vol_ratio"] >= 3)),
    "LONG big runner: up 20%+, closes in top 20% of range, vol 3x+":
        ("long", lambda d: (d["gain"] >= 0.20) & (d["close_pos"] >= 0.80) & (d["vol_ratio"] >= 3)),
    "LONG breakout: new 52-week high, up 5%+, vol 2x+":
        ("long", lambda d: (d["c"] > d["hi250"]) & (d["gain"] >= 0.05) & (d["vol_ratio"] >= 2)),
    "LONG bounce: down 15%+ today on 3x+ volume":
        ("long", lambda d: (d["gain"] <= -0.15) & (d["vol_ratio"] >= 3)),
    "LONG washout: down 25%+ over 5 days, down again today":
        ("long", lambda d: (d["run5"] <= -0.25) & (d["gain"] < 0)),
    "SHORT V3 (live strategy, daily-bar version, sanity check)":
        ("short", lambda d: (d["gain"] >= 0.10) & (d["fade"] >= 0.25) & (d["vol_ratio"] >= 5)
         & (d["vol20"] >= 0.03) & ((d["gain"] >= 0.20) | (d["vol20"] >= 0.05))),
}


def stats(r):
    r = r.dropna()
    if len(r) == 0:
        return "n=0"
    return (f"n={len(r):4d}  avg {r.mean():+6.1%}  (capped avg {r.clip(-1, 1).mean():+6.1%})  median {r.median():+6.1%}  "
            f"win {np.mean(r > 0):4.0%}  +5% or better {np.mean(r >= 0.05):4.0%}  -10% or worse {np.mean(r <= -0.10):4.0%}")


def main():
    u = load_universe()
    u = u[u["smg_exchange_ok"]]
    print(f"universe: {len(u)} stocks")
    df = features(download(list(u["yahoo"])))
    df = df[tradable(df)]
    days = df["date"].nunique()
    L = [f"BACKTEST {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}, {days} trading days, "
         f"{df['yahoo'].nunique()} stocks. Enter at the signal day's close, exit h days later at the close.",
         f"Out-of-sample = signals on/after {OOS.date()}. Returns are for the side traded (short: positive = stock fell).",
         ""]
    for name, (side, rule) in SETUPS.items():
        sig = df[rule(df)]
        L.append(f"{name}   ({len(sig) / max(days, 1):.2f} signals per day)")
        for h in HOLDS:
            r = sig[f"fwd{h}"] * (-1 if side == "short" else 1)
            oos = sig["date"] >= OOS
            L.append(f"   hold {h}d  ALL  {stats(r)}")
            L.append(f"   hold {h}d  OOS  {stats(r[oos])}")
        L.append("")
    text = "\n".join(L)
    out = config.OUTPUT / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    (out / "long_results.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
