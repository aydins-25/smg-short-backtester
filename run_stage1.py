"""
Stage 1: build the full dataset and print a data quality report.

Run:  .venv/bin/python run_stage1.py
(prices.py and edgar.py must have run first; they cache everything.)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config
import features
import marketcap

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def main():
    f = features.build()
    print(f"Features: {len(f):,} rows, {f['yahoo'].nunique()} tickers, "
          f"{f['date'].min().date()} to {f['date'].max().date()}")

    # Candidate tickers = any stock that was ever up 10%+ in a day at $3+ on an SMG exchange.
    # Only these need the slow Yahoo share-count lookup.
    spikes = f[(f["ret"] >= config.MIN_GAIN_PCT) & (f["raw_close"] >= config.MIN_PRICE)
               & (f["date"] >= config.BACKTEST_START)]
    cands = set(spikes["yahoo"])
    print(f"Tickers with at least one 10%+ day at $3+ in the window: {len(cands)}")

    f = marketcap.attach(f, cands)
    f.to_parquet(config.DATA / "features.parquet")

    # ---- data quality report ----
    w = f[f["date"] >= config.BACKTEST_START]
    sp = w[(w["ret"] >= config.MIN_GAIN_PCT) & (w["raw_close"] >= config.MIN_PRICE)]
    print("\nMarket cap source on spike days:")
    print(sp["mcap_source"].value_counts().to_string())
    print(f"Share count older than 120 days on spike days: {(sp['shares_age_days'] > 120).mean():.0%}")
    print(f"No industry code (sector check impossible): {(sp['sic'] == '').mean():.0%} of spike days")
    print(f"Peer level on spike days:\n{sp['peer_level'].value_counts().to_string()}")
    print(f"Raw price differs from adjusted price (a split happened later): "
          f"{(abs(sp['split_factor_after'] - 1) > 1e-6).mean():.0%} of spike days")


if __name__ == "__main__":
    main()
