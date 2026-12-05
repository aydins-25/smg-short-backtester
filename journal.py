"""
Stage 4: trade journal.

Commands
  .venv/bin/python journal.py import FILE     rebuild trades from an SMG transaction export
                                              (lines like: SHORT SELL|-500|AEHL|2026-10-14|11.49)
  .venv/bin/python journal.py add TICKER SHARES PRICE [--date YYYY-MM-DD] [--setup A|B|other] [--note "..."]
                                              log a new short you placed (fills at that day's close)
  .venv/bin/python journal.py cover TICKER PRICE [--date YYYY-MM-DD]
  .venv/bin/python journal.py update          live prices for open shorts, P&L, what to cover today
  .venv/bin/python journal.py week            weekly results vs the backtest

Data: journal/trades.csv (one row per position, open or closed)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config

PATH = config.ROOT / "journal" / "trades.csv"
COLS = ["ticker", "side", "shares", "entry_date", "entry", "exit_date", "exit", "setup", "pnl", "ret", "note"]
BACKTEST = {"avg_ret": 0.037, "win_rate": 0.62, "label": "V2 backtest (Oct 2025 to Oct 2026)"}


def load():
    if PATH.exists():
        t = pd.read_csv(PATH, parse_dates=["entry_date", "exit_date"])
        return t.reindex(columns=COLS)
    return pd.DataFrame(columns=COLS)


def save(t):
    PATH.parent.mkdir(exist_ok=True)
    t = t.copy()
    closed = t["exit"].notna()
    sign = np.where(t["side"] == "short", 1, -1)
    t.loc[closed, "pnl"] = (sign * (t["entry"] - t["exit"]) * t["shares"] - 2 * config.COMMISSION_PER_TRADE)[closed]
    t.loc[closed, "ret"] = (sign * (t["entry"] - t["exit"]) / t["entry"])[closed]
    t.sort_values(["entry_date", "ticker"]).to_csv(PATH, index=False)


def cmd_import(path):
    """Match SMG opens and closes first-in-first-out, per ticker and side."""
    tx = pd.read_csv(path, sep="|", names=["type", "shares", "ticker", "date", "price"])
    tx["date"] = pd.to_datetime(tx["date"])
    tx["shares"] = tx["shares"].abs()
    tx = tx.sort_values("date", kind="stable")
    rows, open_lots = [], {}
    for r in tx.itertuples():
        if r.type in ("SHORT SELL", "BUY"):
            side = "short" if r.type == "SHORT SELL" else "long"
            open_lots.setdefault((r.ticker, side), []).append(
                {"ticker": r.ticker, "side": side, "shares": r.shares, "entry_date": r.date, "entry": r.price})
        else:
            side = "short" if r.type == "SHORT COVER" else "long"
            left = r.shares
            lots = open_lots.get((r.ticker, side), [])
            while left > 0 and lots:
                lot = lots[0]
                take = min(left, lot["shares"])
                rows.append({**lot, "shares": take, "exit_date": r.date, "exit": r.price})
                lot["shares"] -= take
                left -= take
                if lot["shares"] == 0:
                    lots.pop(0)
    for lots in open_lots.values():
        rows += [dict(l) for l in lots if l["shares"] > 0]
    t = pd.DataFrame(rows).reindex(columns=COLS)
    t["setup"] = t["setup"].fillna("imported")
    save(t)
    print(f"Imported {len(t)} positions ({t['exit'].isna().sum()} open) into {PATH}")


def cmd_add(a):
    t = load()
    row = {"ticker": a.ticker.upper(), "side": "short", "shares": a.shares,
           "entry_date": pd.Timestamp(a.date or pd.Timestamp.now(tz="America/Chicago").date()),
           "entry": a.price, "setup": a.setup, "note": a.note}
    t = pd.concat([t, pd.DataFrame([row])], ignore_index=True)
    save(t)
    print(f"Logged short {a.shares} {row['ticker']} @ ${a.price:.2f}")


def cmd_cover(a):
    t = load()
    m = (t["ticker"] == a.ticker.upper()) & t["exit"].isna()
    if not m.any():
        raise SystemExit(f"No open position in {a.ticker.upper()}")
    t.loc[m, "exit"] = a.price
    t.loc[m, "exit_date"] = pd.Timestamp(a.date or pd.Timestamp.now(tz="America/Chicago").date())
    save(t)
    print(f"Covered {a.ticker.upper()} @ ${a.price:.2f}")
    cmd_week(only_last=True)


def cmd_update():
    import yfinance as yf
    t = load()
    o = t[t["exit"].isna()]
    if o.empty:
        print("No open positions.")
        return
    today = pd.Timestamp.now(tz="America/Chicago").normalize().tz_localize(None)
    px = {}
    for tk in o["ticker"].unique():
        try:
            fi = yf.Ticker(tk.replace(".", "-")).fast_info
            px[tk] = (fi["last_price"], fi["previous_close"])
        except Exception:
            px[tk] = (np.nan, np.nan)
    print(f"OPEN POSITIONS  {pd.Timestamp.now(tz='America/Chicago'):%Y-%m-%d %H:%M} Central")
    total = 0
    for r in o.itertuples():
        last, prev = px[r.ticker]
        sign = 1 if r.side == "short" else -1
        pnl = sign * (r.entry - last) * r.shares
        total += pnl if pd.notna(pnl) else 0
        held = len(pd.bdate_range(r.entry_date, today)) - 1
        action = ""
        if r.side == "short":
            late = pd.Timestamp.now(tz="America/Chicago").hour >= 15
            if held >= 1:
                action = ("COVER NEXT TRADING DAY 2:00 to 2:55 PM Central (1-day hold rule, already overdue)" if late
                          else "COVER TODAY 2:00 to 2:55 PM Central (1-day hold rule)")
            else:
                action = "entered today, cover next trading day" if late else "entered today, cover tomorrow"
            if pd.notna(last) and last > r.entry * 1.3:
                action += "  | up 30%+ against you: this is the blowup case, do not add, cover on schedule"
        print(f"  {r.ticker:6s} {r.side:5s} {int(r.shares):>6,} @ ${r.entry:.2f}  now ${last:.2f} "
              f"(today {last / prev - 1:+.1%})  P&L ${pnl:,.0f}  held {held}d  {action}")
    print(f"  Total open P&L ${total:,.0f}")


def cmd_week(only_last=False):
    t = load()
    c = t[t["exit"].notna()].copy()
    if c.empty:
        print("No closed trades yet.")
        return
    c["week"] = c["exit_date"].dt.to_period("W")
    if only_last:
        c = c[c["week"] == c["week"].max()]
    g = c.groupby("week").agg(trades=("pnl", "size"), pnl=("pnl", "sum"), avg_ret=("ret", "mean"),
                              win_rate=("ret", lambda r: (r > 0).mean()))
    print("WEEKLY RESULTS (closed trades)")
    for w, r in g.iterrows():
        print(f"  {w}: {int(r.trades)} trades  P&L ${r.pnl:,.0f}  avg {r.avg_ret:+.2%}  win {r.win_rate:.0%}")
    s = c[c["side"] == "short"]
    if len(s):
        print(f"  All shorts: {len(s)} trades, avg {s['ret'].mean():+.2%}, win {(s['ret'] > 0).mean():.0%}, "
              f"P&L ${s['pnl'].sum():,.0f}")
        print(f"  Compare: {BACKTEST['label']} avg {BACKTEST['avg_ret']:+.1%}, win {BACKTEST['win_rate']:.0%}")
        v2 = s[s["setup"].isin(["A", "B"])]
        if len(v2):
            print(f"  V2-setup shorts only: {len(v2)} trades, avg {v2['ret'].mean():+.2%}, win {(v2['ret'] > 0).mean():.0%}")
        if len(s) < 30:
            print("  Under 30 trades: too few to judge the strategy either way.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import"); i.add_argument("file")
    a = sub.add_parser("add"); a.add_argument("ticker"); a.add_argument("shares", type=int); a.add_argument("price", type=float)
    a.add_argument("--date"); a.add_argument("--setup", default="other"); a.add_argument("--note", default="")
    c = sub.add_parser("cover"); c.add_argument("ticker"); c.add_argument("price", type=float); c.add_argument("--date")
    sub.add_parser("update"); sub.add_parser("week")
    x = ap.parse_args()
    {"import": lambda: cmd_import(x.file), "add": lambda: cmd_add(x), "cover": lambda: cmd_cover(x),
     "update": cmd_update, "week": cmd_week}[x.cmd]()


if __name__ == "__main__":
    main()
