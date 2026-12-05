"""
Run your REAL SMG shorts through the backtest rules.
Signal day = the SMG transaction date (your fills match that day's close).
Input: journal/smg_transactions_*.txt (exported from SMG), journal/smg_realized_*.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import backtest as bt
import news

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)

tx = pd.read_csv(sorted(Path("journal").glob("smg_transactions_*.txt"))[-1], sep="|",
                 names=["type", "shares", "ticker", "date", "price"])
tx["date"] = pd.to_datetime(tx["date"])
shorts = tx[tx["type"] == "SHORT SELL"].drop_duplicates(["ticker", "date"])
real = pd.read_csv(sorted(Path("journal").glob("smg_realized_*.csv"))[-1])
real = real[real["shares"] > 0].groupby("ticker")["gain"].sum()     # shorts have positive shares here

f = bt.load_features()
c = f.merge(shorts[["ticker", "date", "price"]], on=["ticker", "date"])
c = bt.add_filing_flags(c)
rows = []
for r in c.itertuples():
    s = news.summarize(news.headlines_for_day(r.ticker, r.name, r.date))
    s.update({"ticker": r.ticker, "date": r.date, "news_checked": True})
    rows.append(s)
c = c.merge(pd.DataFrame(rows), on=["ticker", "date"])
c = bt.add_signals(c)
c["real_pnl"] = c["ticker"].map(real)
c["next_day_ret_short"] = (c["close"] - c["close_t1"]) / c["close"]
c["passes_fade_nonews"] = c["sig_fade"] & c["sig_no_news"] & ~c["rule3_flag"]
cols = ["ticker", "date", "ret", "fade_ratio", "score", "rule3_flag", "sig_no_news", "passes_fade_nonews",
        "next_day_ret_short", "real_pnl", "news_top"]
out = c[cols].sort_values("date")
print(out.round(3).to_string(index=False))
print()
for k, g in c.groupby("passes_fade_nonews"):
    print(f"passes fade + no news + Rule3-safe = {k}: {len(g)} shorts, real P&L ${g['real_pnl'].sum():,.0f}, "
          f"avg next-day short return {g['next_day_ret_short'].mean():+.2%}")
