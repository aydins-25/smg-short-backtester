"""
Open-pick tracker. Every pick the scanner recommends is remembered in site/data/trades.json (published with the
website, so the next day's run gets it back), and each day the scan says COVER or HOLD for the ones still open.

It tracks the scanner's recommendations, not your actual SMG account: if you skipped a pick, ignore its line.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import live

PATH = config.ROOT / "site" / "data" / "trades.json"


def load():
    try:
        return json.loads(PATH.read_text())
    except (OSError, ValueError):
        return []


def save(trades):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(trades, indent=1))


def trading_days(start, end):
    return int(np.busday_count(pd.Timestamp(start).date(), pd.Timestamp(end).date()))


def cover_date(start, hold):
    return (pd.Timestamp(start) + pd.tseries.offsets.BDay(hold)).date().isoformat()


def check(trades, session, earn_next):
    """Verdict for every open pick: list of (trade, verdict, reason, price, pnl)."""
    open_ = [t for t in trades if t["status"] == "open" and t["date"] < session.date().isoformat()]
    if not open_:
        return []
    px = live.intraday_today(sorted({t["yahoo"] for t in open_}))
    price = dict(zip(px["yahoo"], px["price"])) if len(px) else {}
    soon = set(earn_next["symbol"]) if len(earn_next) else set()
    out = []
    for t in open_:
        held = trading_days(t["date"], session)
        p = price.get(t["yahoo"])
        pnl = (t["entry"] - p) / t["entry"] if p else np.nan     # short: positive = stock fell
        if held >= t["hold_days"]:
            verdict, why = "COVER", f"day {held} of {t['hold_days']}, hold period done"
        elif p and p >= t["entry"] * (1 + config.STOP_AGAINST):
            verdict, why = "COVER", f"up {-pnl:.0%} against you (stop is {config.STOP_AGAINST:.0%})"
        elif t["ticker"] in soon:
            verdict, why = "COVER", "earnings tomorrow, don't hold through it"
        else:
            verdict, why = "HOLD", f"day {held} of {t['hold_days']}, cover on {t['cover_on']}"
        out.append((t, verdict, why, p, pnl))
        if verdict == "COVER":
            t["status"], t["closed"] = "covered", session.date().isoformat()
            t["exit"] = p
    return out


def add(trades, rows, session):
    """rows: (row, dollars, kind, hold_days) for today's picks."""
    day = session.date().isoformat()
    have = {(t["ticker"], t["date"]) for t in trades}
    for r, dollars, kind, hold in rows:
        if (r["ticker"], day) in have:
            continue
        shares = max(config.MIN_SHORT_SHARES, int(dollars // r["price"]))
        trades.append({"ticker": r["ticker"], "yahoo": r["yahoo"], "date": day, "entry": round(float(r["price"]), 4),
                       "shares": shares, "dollars": dollars, "kind": kind, "hold_days": hold,
                       "cover_on": cover_date(session, hold), "status": "open"})
    return trades


def real_check(path, trades, session, earn_next):
    """COVER CHECK from your real SMG positions (output/smg/positions.json, written by smg_portfolio.py this run).
    Scanner picks keep their rule (strong 5 days, backup 1 day); your own picks get only the 40% stop and earnings check."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    soon = {s.replace(".", "").replace("-", "") for s in earn_next["symbol"]} if len(earn_next) else set()
    acct = data.get("account", {})
    lines = [f"YOUR SMG ACCOUNT ({data.get('as_of', '')}): equity {acct.get('Total Equity')}, "
             f"buying power {acct.get('Buying Power')}, region rank {acct.get('Rank Region')}"]
    def pick_for(p):
        m = [t for t in trades if t["ticker"].replace(".", "").replace("-", "") == p["ticker"] and t["date"] <= p["opened"]]
        return max(m, key=lambda t: t["date"]) if m else None

    # SMG's price can be a day old (Nov 2: GTNA showed $7.72 while it traded at $8.80), so use the live price.
    shorts = [p for p in data.get("positions", []) if p["side"] == "short"]
    ysym = {p["ticker"]: (pick_for(p) or {}).get("yahoo") or p["ticker"] for p in shorts}
    try:
        px_live = live.intraday_today(sorted(set(ysym.values())))
        px_live = dict(zip(px_live["yahoo"], px_live["price"])) if len(px_live) else {}
    except Exception as e:                     # never lose the cover check over a price fetch
        print("   live prices for the cover check failed:", type(e).__name__)
        px_live = {}
    for p in data.get("positions", []):
        if p["side"] != "short":
            lines.append(f"   LONG   {p['ticker']} {abs(p['qty'] or 0):,.0f} sh (not tracked)")
            continue
        qty = abs(p["qty"] or 0)
        entry = abs(p["cost"] or 0) / qty if qty else None
        smg_px, px = p["price"], px_live.get(ysym[p["ticker"]])
        src = "live" if px else "SMG price, live n/a"
        px = float(px) if px else smg_px
        pnl = (entry - px) / entry if entry and px else None
        gain = (entry - px) * qty if entry and px else p["gain"]
        if src == "live" and smg_px:
            src += f"; SMG shows ${smg_px:.2f}"
        held = trading_days(p["opened"], session)
        pick = pick_for(p)
        hold = pick["hold_days"] if pick else None
        if pnl is not None and pnl <= -config.STOP_AGAINST:
            v, why = "COVER", f"up {-pnl:.0%} against you (stop is {config.STOP_AGAINST:.0%})"
        elif p["ticker"] in soon:
            v, why = "COVER", "earnings tomorrow, don't hold through it"
        elif hold and held >= hold:
            v, why = "COVER", f"day {held} of {hold} ({'strong pick' if hold > 1 else 'backup'}), hold period done"
        elif hold:
            v, why = "HOLD", f"day {held} of {hold}, cover on {cover_date(p['opened'], hold)}"
        else:
            v, why = "YOURS", f"day {held}, your own pick (not from the scanner): no tested rule, your call"
        now = (f"entry ${entry:.2f}, now ${px:.2f} ({src}), {pnl:+.1%} (${gain:+,.0f})"
               if pnl is not None else "price n/a")
        lines.append(f"   {v:5s} {p['ticker']} short {qty:,.0f} sh since {p['opened']}: {now}. {why}")
    return lines
