"""
Fetch Google News headlines for every backtest candidate (top gainers that pass SMG rules).
Slow on purpose (~1 query per second) and cached, so you can stop and rerun any time.
Rows that already show a fade are fetched first, since the screen cares most about them.

Run:  .venv/bin/python fetch_news_history.py
      .venv/bin/python fetch_news_history.py --resummarize   (after changing news.py rules)
      .venv/bin/python fetch_news_history.py --v2            (only the V2 strategy signal days)
Output: data/news_history.parquet (one row per ticker + signal day)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import backtest
import config
import news


def main():
    if "--v2" in sys.argv:
        # V2 signal rows from research.py (spike-fade-volume or gap-fade-volume)
        w = pd.read_parquet(config.DATA / "research_universe.parquet")
        v = w["vol_ratio30"] >= config.V2_MIN_VOL_RATIO
        a = (w["ret"] >= config.V2_MIN_GAIN) & (w["fade_ratio"] >= config.V2_MIN_FADE) & v
        b = (w["gap_open"] >= config.V2_MIN_GAP) & (w["snap_price"] < w["open"]) & v
        c = w[(a | b).fillna(False)]
    else:
        f = backtest.load_features()
        c = backtest.candidates(f, model="snap")
        c = c.sort_values(["fade_ratio"], ascending=False)
    out_path = config.DATA / "news_history.parquet"
    if "--resummarize" in sys.argv and out_path.exists():
        out_path.unlink()      # raw Google results stay cached, so this only re-applies the rules
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["ticker", "date"])
    seen = set(zip(done["ticker"], pd.to_datetime(done["date"])))
    todo = [r for r in c.itertuples() if (r.ticker, r.date) not in seen]
    print(f"candidates: {len(c)}, already done: {len(seen)}, to fetch: {len(todo)}", flush=True)

    rows = []
    for i, r in enumerate(todo):
        h = news.headlines_for_day(r.ticker, r.name, r.date)
        s = news.summarize(h)
        s.update({"ticker": r.ticker, "date": r.date})
        rows.append(s)
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done["date"] = pd.to_datetime(done["date"])
            done.to_parquet(out_path)
            rows = []
            print(f"  {i + 1}/{len(todo)} fetched, {done['news_kill'].mean():.0%} have a kill-type headline", flush=True)


if __name__ == "__main__":
    main()
