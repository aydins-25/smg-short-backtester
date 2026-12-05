"""
Survivorship bias check.

Our ticker list comes from TODAY's Nasdaq Trader files, so any stock that
delisted during the backtest window is missing. Many spiked junk stocks
(exactly what you short) later delist after reverse splits fail or the company
runs out of cash. Shorting those would usually have WON, so leaving them out
probably makes the backtest look WORSE for shorts, but they can also be
stocks that got bought out at a premium (a short LOSS). Either way we need the size.

Method: an exchange files Form 25-NSE with the SEC when it removes a stock.
We read EDGAR's quarterly form index (gzip, ~4 MB each) for every Form 25-NSE
in the window, then try to pull prices for those companies from Yahoo.
"""
import gzip
import io
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from edgar import get


def form25_filings():
    rows = []
    for year, q in [(2025, 4), (2026, 1), (2026, 2), (2026, 3), (2026, 4)]:
        path = config.EDGAR / f"form_{year}Q{q}.gz"
        if not path.exists():
            r = get(f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/form.gz")
            if r.status_code != 200:
                print(f"no index for {year} Q{q}")
                continue
            path.write_bytes(r.content)
        text = gzip.decompress(path.read_bytes()).decode("latin-1")
        for line in text.splitlines():
            if line.startswith("25-NSE ") or line.startswith("25 "):
                # fixed-width: form type, company name, CIK, date, file name
                parts = line.split()
                form = parts[0]
                fname = parts[-1]
                d = parts[-2]
                cik = int(parts[-3])
                name = " ".join(parts[1:-3])
                rows.append({"form": form, "name": name, "cik": cik, "date": d, "file": fname})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def main():
    f25 = form25_filings()
    f25 = f25[f25["date"] >= config.BACKTEST_START]
    print(f"Form 25 / 25-NSE filings since {config.BACKTEST_START}: {len(f25)} ({f25['cik'].nunique()} companies)")

    tc = pd.read_parquet(config.DATA / "ticker_cik.parquet")
    listed_ciks = set(tc["cik"].dropna().astype(int))
    gone = f25[~f25["cik"].isin(listed_ciks)].drop_duplicates("cik")
    print(f"  of those, companies with NO stock in today's universe: {len(gone)}")
    print("  (the rest still have another listed security, or delisted only a warrant/note/preferred)")
    gone.to_parquet(config.DATA / "delisted_form25.parquet")
    return gone


def classify_delisted():
    """
    For each delisted company, read its SEC submissions file: former tickers, and
    whether it filed merger/tender paperwork (bought out) or not (failed, moved to OTC).
    """
    import json
    from edgar import get
    g = pd.read_parquet(config.DATA / "delisted_form25.parquet")
    cache = config.EDGAR / "submissions_delisted"
    cache.mkdir(exist_ok=True)
    merger_forms = {"DEFM14A", "DEFM14C", "S-4", "S-4/A", "SC TO-T", "SC 14D9", "425"}
    rows = []
    for cik in g["cik"]:
        p = cache / f"{cik}.json"
        if not p.exists():
            r = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            if r.status_code != 200:
                continue
            p.write_bytes(r.content)
        j = json.loads(p.read_text())
        rec = pd.DataFrame(j["filings"]["recent"])
        forms = set(rec.loc[rec["filingDate"] >= "2025-06-01", "form"])
        rows.append({"cik": cik, "name": j["name"], "tickers": ",".join(j.get("tickers") or []),
                     "sic": j.get("sicDescription"), "merger": bool(forms & merger_forms),
                     "last_form25": g.loc[g["cik"] == cik, "date"].max()})
    d = pd.DataFrame(rows)
    d.to_parquet(config.DATA / "delisted_info.parquet")
    print(f"delisted companies: {len(d)}, with merger/tender paperwork: {d['merger'].sum()}")
    return d


def add_priceable_delisted():
    """
    Add delisted stocks that Yahoo still has prices for (mostly ones that moved to OTC).
    They count as SMG-eligible only BEFORE their Form 25 delisting date.
    Writes data/universe_delisted.parquet, which features.py merges in.
    """
    d = pd.read_parquet(config.DATA / "delisted_info.parquet")
    u = pd.read_parquet(config.DATA / "universe.parquet")
    rows = []
    for _, r in d.iterrows():
        for t in [t for t in r["tickers"].split(",") if t]:
            if t in set(u["ticker"]) or "-" in t:
                continue   # still listed (another class) or a preferred/warrant symbol
            rows.append({"ticker": t, "yahoo": t, "name": r["name"], "exchange": "DELISTED",
                         "delist_date": r["last_form25"], "merger": r["merger"], "cik": r["cik"]})
    x = pd.DataFrame(rows).drop_duplicates("ticker")
    x.to_parquet(config.DATA / "universe_delisted.parquet")
    print(f"delisted tickers to price: {len(x)}")
    return x


if __name__ == "__main__":
    main()
    classify_delisted()
    add_priceable_delisted()
