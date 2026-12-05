"""
Market cap of one or more tickers from every source the scanner uses, and whether it clears SMG's floor.
    python check_mcap.py GOW ATGL
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config
import edgar
import live

cik = edgar.ticker_map().set_index("ticker")["cik"]
nas = live.nasdaq_screener().set_index("ticker")
floor = config.MIN_MARKET_CAP * config.MCAP_SAFETY
for t in [x.upper() for x in sys.argv[1:]]:
    fi = yf.Ticker(t).fast_info
    price = fi.get("lastPrice") or fi.get("last_price")
    srcs = {}
    if fi.get("shares"):
        srcs["yahoo_quote"] = fi["shares"] * price
    if t in nas.index and nas.at[t, "last"]:
        srcs["nasdaq"] = nas.at[t, "mcap_nasdaq"] / nas.at[t, "last"] * price
    srcs.update(live.mcap_sources(t, cik.get(t), price))
    low = min(srcs.values()) if srcs else float("nan")
    print(f"{t}  price ${price:.2f}  lowest ${low / 1e6:,.1f}M  -> {'PASS' if low >= floor and 'sec' in srcs else 'FAIL'} (need ${floor / 1e6:.1f}M+ and an SEC share count)")
    for k, v in srcs.items():
        print(f"   {k:14s} ${v / 1e6:,.1f}M")
