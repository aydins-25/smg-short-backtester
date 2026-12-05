"""
SEC EDGAR data (free, no key, but the SEC requires a User-Agent with contact info
and allows at most 10 requests per second).

What we pull:
1. company_tickers_exchange.json -> ticker to CIK (SEC company id) map
2. submissions/CIK##########.json for every company -> industry code (SIC)
   and the list of filings (form type, filing date, accepted time)
3. XBRL "frames" -> shares outstanding reported on 10-Q/10-K covers, for
   every company, one request per quarter. Used for historical market cap.

Output: data/edgar_companies.parquet, data/edgar_filings.parquet,
        data/edgar_shares.parquet
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

S = requests.Session()
S.headers["User-Agent"] = config.SEC_USER_AGENT
_last = [0.0]


def get(url):
    """GET with the SEC rate limit respected."""
    wait = 1 / config.SEC_MAX_PER_SEC - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    for attempt in range(4):
        r = S.get(url, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        return r
    return r


def ticker_map():
    path = config.EDGAR / "company_tickers_exchange.json"
    if not path.exists():
        path.write_bytes(get("https://www.sec.gov/files/company_tickers_exchange.json").content)
    j = json.loads(path.read_text())
    m = pd.DataFrame(j["data"], columns=j["fields"])
    m["ticker"] = m["ticker"].str.upper().str.replace("-", ".", regex=False)
    return m


# Filing types we care about, and why
FORMS_KEEP = {
    "8-K", "8-K/A", "6-K", "6-K/A",               # company news / material events
    "S-1", "S-1/A", "F-1", "F-1/A",               # registration (IPO or resale)
    "S-3", "S-3/A", "F-3", "F-3/A", "S-3ASR", "F-3ASR",  # shelf registration (dilution tool)
    "424B1", "424B2", "424B3", "424B4", "424B5", "424B7",  # prospectus (shares being sold)
    "EFFECT", "25", "25-NSE", "15-12B", "15-12G",  # effectiveness, delisting, deregistration
    "10-Q", "10-K", "20-F", "40-F",               # periodic reports (earnings proxy)
    "SC 13D", "SC 13D/A", "SCHEDULE 13D",         # activist / large holder
}


def submissions(force=False):
    u = pd.read_parquet(config.DATA / "universe.parquet")
    m = ticker_map()
    u = u.merge(m[["ticker", "cik"]], on="ticker", how="left")
    have = u.dropna(subset=["cik"])
    print(f"{len(have)}/{len(u)} universe tickers have an SEC CIK")
    cache = config.EDGAR / "submissions"
    cache.mkdir(parents=True, exist_ok=True)

    companies, filings = [], []
    ciks = sorted(set(have["cik"].astype(int)))
    for n, cik in enumerate(ciks):
        path = cache / f"{cik}.json"
        if force or not path.exists():
            r = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            if r.status_code != 200:
                continue
            path.write_bytes(r.content)
        j = json.loads(path.read_text())
        companies.append({
            "cik": cik, "sic": j.get("sic") or "", "sic_desc": j.get("sicDescription") or "",
            "state_inc": j.get("stateOfIncorporation") or "", "filer_category": j.get("category") or "",
            "former_names": len(j.get("formerNames") or []),
        })
        rec = pd.DataFrame(j["filings"]["recent"])
        if len(rec):
            rec = rec[rec["form"].isin(FORMS_KEEP)][["form", "filingDate", "acceptanceDateTime", "items"]]
            rec["cik"] = cik
            filings.append(rec)
        if n % 500 == 0:
            print(f"  {n}/{len(ciks)} companies")

    comp = pd.DataFrame(companies)
    fil = pd.concat(filings, ignore_index=True)
    fil["filing_date"] = pd.to_datetime(fil["filingDate"])
    # accepted time is UTC-ish ISO. Convert to New York time to know if it came after the close.
    fil["accepted_ny"] = (
        pd.to_datetime(fil["acceptanceDateTime"], utc=True, errors="coerce").dt.tz_convert("America/New_York").dt.tz_localize(None)
    )
    fil = fil.drop(columns=["filingDate", "acceptanceDateTime"])
    comp.to_parquet(config.DATA / "edgar_companies.parquet")
    fil.to_parquet(config.DATA / "edgar_filings.parquet")
    u[["ticker", "cik"]].to_parquet(config.DATA / "ticker_cik.parquet")
    return comp, fil


def shares_frames():
    """Shares outstanding from 10-Q/10-K cover pages, every quarter, every company."""
    rows = []
    for year in range(2024, 2027):
        for q in range(1, 5):
            ccp = f"CY{year}Q{q}I"
            path = config.EDGAR / f"frame_{ccp}.json"
            if not path.exists():
                r = get(f"https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/{ccp}.json")
                if r.status_code != 200:
                    continue
                path.write_bytes(r.content)
            d = pd.DataFrame(json.loads(path.read_text())["data"])
            d["frame"] = ccp
            rows.append(d)
    s = pd.concat(rows, ignore_index=True)[["cik", "end", "val", "frame"]]
    s["end"] = pd.to_datetime(s["end"])
    s = s.rename(columns={"val": "shares", "end": "as_of"})
    s.to_parquet(config.DATA / "edgar_shares.parquet")
    print(f"share counts: {len(s)} rows, {s['cik'].nunique()} companies, frames {s['frame'].min()} to {s['frame'].max()}")
    return s


if __name__ == "__main__":
    shares_frames()
    comp, fil = submissions()
    print(f"{len(comp)} companies, {len(fil):,} filings kept")
    print(fil["form"].value_counts().head(20).to_string())
