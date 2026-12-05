"""
Live data for the daily scanner. All free, no keys.

- Nasdaq screener: every listed stock's last price, % change, volume, market cap,
  industry in one request (~3 seconds).
- Yahoo (yfinance): today's 5-minute bars for movers (open, high, low, volume so far)
  and 3 months of daily bars for context (prev close, 30-day avg volume, RSI, averages).
- Nasdaq calendars: US economic releases and earnings dates.
- SEC EDGAR: fresh filings list for each candidate.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36",
    "Accept": "application/json", "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/",
}


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[$,%]", "", regex=True).replace({"": np.nan, "NA": np.nan}),
                         errors="coerce")


def nasdaq_screener():
    r = requests.get("https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&offset=0&download=true",
                     headers=NASDAQ_HEADERS, timeout=60)
    d = pd.DataFrame(r.json()["data"]["rows"])
    d["last"] = _num(d["lastsale"])
    d["pct"] = _num(d["pctchange"]) / 100
    d["volume"] = _num(d["volume"])
    d["mcap_nasdaq"] = _num(d["marketCap"])
    d["ticker"] = d["symbol"].str.strip().str.replace("/", ".", regex=False)
    d["fetched_at"] = pd.Timestamp.now(tz="America/Chicago").tz_localize(None)
    return d[["ticker", "name", "last", "pct", "volume", "mcap_nasdaq", "industry", "sector", "country", "ipoyear",
              "fetched_at"]]


def yahoo_quotes(min_pct=-100.0):
    """
    Live quotes for every Nasdaq/NYSE/NYSE American stock above a % change, from Yahoo's
    server-side screener (about 1 second per 250 stocks). Every quote carries its own
    timestamp, so stale data can be detected. (Nasdaq's screener served Friday's prices on
    Monday evening, which is why it is no longer used for prices.)
    """
    from yfinance import EquityQuery as Q
    q = Q("and", [Q("gt", ["percentchange", min_pct]),
                  Q("is-in", ["exchange", "NMS", "NYQ", "NGM", "NCM", "ASE"]),
                  Q("gt", ["intradayprice", 0.5])])
    res, off = [], 0
    while True:
        r = yf.screen(q, sortField="percentchange", sortAsc=False, size=250, offset=off)
        qs = r.get("quotes", [])
        res += qs
        if len(qs) < 250 or off > 12000:
            break
        off += 250
    d = pd.DataFrame(res)
    if d.empty:
        return d
    out = pd.DataFrame({
        "yahoo": d["symbol"],
        "price": d["regularMarketPrice"], "pct": d["regularMarketChangePercent"] / 100,
        "open": d.get("regularMarketOpen"), "high": d.get("regularMarketDayHigh"), "low": d.get("regularMarketDayLow"),
        "volume_today": d.get("regularMarketVolume"), "prev_close_q": d.get("regularMarketPreviousClose"),
        "shares_out": d.get("sharesOutstanding"), "long_name": d.get("longName"),
        "quote_time_ny": pd.to_datetime(d["regularMarketTime"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None),
        "earnings_ts": pd.to_datetime(d.get("earningsTimestamp"), unit="s", utc=True, errors="coerce"),
    })
    return out.drop_duplicates("yahoo")


def intraday_today(tickers):
    """Today's 5-minute bars -> open, high, low, last, volume so far, last bar time (New York)."""
    if not tickers:
        return pd.DataFrame()
    d = yf.download(tickers, period="1d", interval="5m", prepost=False, auto_adjust=False,
                    group_by="ticker", threads=True, progress=False)
    rows = []
    for t in tickers:
        if t not in d.columns.get_level_values(0):
            continue
        x = d[t].dropna(subset=["Close"])
        if x.empty:
            continue
        idx = x.index.tz_convert("America/New_York")
        rows.append({"yahoo": t, "session": idx[-1].normalize().tz_localize(None), "open": x["Open"].iloc[0],
                     "high": x["High"].max(), "low": x["Low"].min(), "price": x["Close"].iloc[-1],
                     "volume_today": x["Volume"].sum(), "last_bar_ny": idx[-1].tz_localize(None),
                     # the time the day's high printed: a high set in the last 30 minutes is a warning
                     "high_time_ny": idx[int(np.argmax(x["High"].values))].tz_localize(None)})
    return pd.DataFrame(rows)


def daily_context(tickers, session):
    """Up to 3 months of daily bars BEFORE today's session, for averages and indicators."""
    if not tickers:
        return pd.DataFrame()
    d = yf.download(tickers, period="1y", interval="1d", auto_adjust=False, actions=True,
                    group_by="ticker", threads=True, progress=False)
    rows = []
    for t in tickers:
        if t not in d.columns.get_level_values(0):
            continue
        x = d[t].dropna(subset=["Close"]).copy()
        x.index = pd.to_datetime(x.index).tz_localize(None)
        x = x[x.index < session]                 # history only, today is handled by intraday_today
        if len(x) < 2:
            rows.append({"yahoo": t, "history_days": len(x)})
            continue
        c, v = x["Close"], x["Volume"]
        delta = c.diff()
        up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        splits = x["Stock Splits"] if "Stock Splits" in x else pd.Series(dtype=float)
        rs = splits[(splits > 0) & (splits < 1)]
        rows.append({
            "yahoo": t, "history_days": len(x), "prev_close": c.iloc[-1], "prev_high": x["High"].iloc[-1],
            "prev_ret": c.iloc[-1] / c.iloc[-2] - 1,
            "vol_avg30": v.tail(30).mean(), "vol_avg20": v.tail(20).mean(),
            "close_5d_ago": c.iloc[-6] if len(c) >= 6 else np.nan,
            "ma20": c.tail(20).mean() if len(c) >= 20 else np.nan,
            "ma50": c.tail(50).mean() if len(c) >= 50 else np.nan,
            "ma200": c.tail(200).mean() if len(c) >= 200 else np.nan,
            "rsi_prev": float(100 - 100 / (1 + up.iloc[-1] / dn.iloc[-1])) if dn.iloc[-1] > 0 else 100.0,
            "first_date": x.index[0],
            "last_reverse_split": rs.index[-1] if len(rs) else pd.NaT,
            "support_10d": x["Low"].tail(10).min(),
            # typical daily move: average absolute close-to-close change over the last 20 sessions
            "vol20": c.pct_change().abs().tail(20).mean() if len(c) >= 11 else np.nan,
        })
    return pd.DataFrame(rows)


def economic_events(day):
    """US economic releases for one date (Nasdaq calendar)."""
    try:
        r = requests.get(f"https://api.nasdaq.com/api/calendar/economicevents?date={pd.Timestamp(day).date()}",
                         headers=NASDAQ_HEADERS, timeout=30)
        rows = (r.json().get("data") or {}).get("rows") or []
    except Exception:
        return pd.DataFrame(columns=["gmt", "eventName"])
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d = d[d["country"].str.contains("United States", na=False)]
    pat = "|".join(config.MACRO_KEYWORDS)
    d["major"] = d["eventName"].str.contains(pat, case=False, na=False)
    return d[["gmt", "eventName", "major"]]


def earnings_on(day):
    """Tickers reporting earnings on a date, with time (pre-market / after-hours)."""
    try:
        r = requests.get(f"https://api.nasdaq.com/api/calendar/earnings?date={pd.Timestamp(day).date()}",
                         headers=NASDAQ_HEADERS, timeout=30)
        rows = (r.json().get("data") or {}).get("rows") or []
    except Exception:
        return pd.DataFrame(columns=["symbol", "time"])
    d = pd.DataFrame(rows)
    return d[["symbol", "time", "name"]] if len(d) else pd.DataFrame(columns=["symbol", "time", "name"])


def fresh_filings(cik, since):
    """Pull the company's SEC filing list live (not the cache) and return filings since a timestamp."""
    from edgar import get
    try:
        r = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
        rec = pd.DataFrame(r.json()["filings"]["recent"])
    except Exception:
        return pd.DataFrame(columns=["form", "accepted_ny"])
    rec["accepted_ny"] = (pd.to_datetime(rec["acceptanceDateTime"], utc=True, errors="coerce")
                          .dt.tz_convert("America/New_York").dt.tz_localize(None))
    rec["filing_date"] = pd.to_datetime(rec["filingDate"])
    return rec[rec["filing_date"] >= pd.Timestamp(since) - pd.Timedelta(days=400)][
        ["form", "filing_date", "accepted_ny", "items"]]


def float_shares(ticker):
    try:
        i = yf.Ticker(ticker).info
        return i.get("floatShares"), i.get("sharesOutstanding"), i.get("shortPercentOfFloat")
    except Exception:
        return None, None, None


def sec_shares(cik):
    """Latest shares outstanding the company reported to the SEC (10-Q/10-K/20-F cover), with its date."""
    from edgar import get
    try:
        r = get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{int(cik):010d}/dei/EntityCommonStockSharesOutstanding.json")
        rows = [x for v in r.json()["units"].values() for x in v]
    except Exception:
        return None, None
    if not rows:
        return None, None
    d = pd.DataFrame(rows)
    d["end"] = pd.to_datetime(d["end"])
    d = d[d["end"] == d["end"].max()]
    return float(d["val"].sum()), d["end"].iloc[0]   # several share classes report separately on the same date


def mcap_sources(yahoo, cik, price):
    """
    Market cap from every free source, at `price`. SMG rejected GOW at "$193M" (Yahoo/Nasdaq share
    counts) when its real cap was ~$13M, so one bad share count must never be enough to pass.
    SEC share counts are split-adjusted for any split after the filing date.
    """
    out = {}
    try:
        t = yf.Ticker(yahoo)
        i = t.info
        if i.get("marketCap") and i.get("currentPrice"):
            out["yahoo_info"] = i["marketCap"] / i["currentPrice"] * price
        if i.get("impliedSharesOutstanding"):
            out["yahoo_implied"] = i["impliedSharesOutstanding"] * price
        splits = t.splits
        splits.index = pd.to_datetime(splits.index).tz_localize(None)
    except Exception:
        splits = pd.Series(dtype=float)
    if pd.notna(cik):
        sh, as_of = sec_shares(cik)
        if sh:
            for ratio in splits[splits.index > as_of]:
                sh *= ratio            # 1-for-10 reverse split shows as 0.1
            out["sec"] = sh * price
    return out
