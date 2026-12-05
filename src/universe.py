"""
Build the list of stocks SMG lets you trade: Nasdaq and NYSE common stocks.

Source: Nasdaq Trader symbol directory (updated daily, free, no key).
  nasdaqlisted.txt  -> every Nasdaq listing
  otherlisted.txt   -> NYSE, NYSE American, NYSE Arca, Cboe, IEX listings

Output: data/universe.parquet with one row per ticker.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

URLS = {
    "nasdaqlisted.txt": "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "otherlisted.txt": "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
}

# Words in the security name that mean "not a plain common stock".
# ADRs (American Depositary Shares of common stock) are kept because SMG lists them.
NOT_COMMON = re.compile(
    r"warrant|\bunits?\b|\brights?\b|preferred|pfd|depositary shares? each representing (?:a )?1/|"
    r"\bnotes?\b|debenture|% |percent|trust preferred|subordinated|\bperpetual\b|"
    r"\betf\b|\betn\b|exchange traded|\bfund\b|\bindex\b|ishares|proshares|direxion",
    re.IGNORECASE,
)

# otherlisted.txt exchange codes
OTHER_EXCHANGES = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}


def download(force=False):
    config.RAW.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        path = config.RAW / name
        if force or not path.exists():
            path.write_bytes(requests.get(url, timeout=30).content)


def read_pipe_file(path):
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False)
    # last line is "File Creation Time: ..." -> drop it, but print it so dates are confirmed
    stamp = df.iloc[-1, 0]
    print(f"{path.name}: {stamp}")
    return df.iloc[:-1]


def build():
    download()
    nas = read_pipe_file(config.RAW / "nasdaqlisted.txt")
    nas = pd.DataFrame({
        "ticker": nas["Symbol"],
        "name": nas["Security Name"],
        "exchange": "NASDAQ",
        "is_etf": nas["ETF"] == "Y",
        "is_test": nas["Test Issue"] == "Y",
        # Nasdaq financial status: N normal, D deficient (listing rule problem),
        # E delinquent filer, Q bankrupt, G/H/J/K combinations
        "nasdaq_status": nas["Financial Status"],
    })

    oth = read_pipe_file(config.RAW / "otherlisted.txt")
    oth = pd.DataFrame({
        "ticker": oth["ACT Symbol"],
        "name": oth["Security Name"],
        "exchange": oth["Exchange"].map(OTHER_EXCHANGES).fillna("OTHER-" + oth["Exchange"]),
        "is_etf": oth["ETF"] == "Y",
        "is_test": oth["Test Issue"] == "Y",
        "nasdaq_status": "",
    })

    u = pd.concat([nas, oth], ignore_index=True)
    total = len(u)

    # Symbols with $ (preferreds) or ".WS", ".U", ".R" (warrants, units, rights) in ACT format
    bad_symbol = u["ticker"].str.contains(r"\$|\.WS|\.U$|\.R$|\.W$", regex=True)
    # Nasdaq 5-letter symbols ending in W (warrant), U (unit), R (right) are usually not common
    nasdaq_suffix = (u["exchange"] == "NASDAQ") & u["ticker"].str.match(r"^[A-Z]{4}[WUR]$")
    bad_name = u["name"].str.contains(NOT_COMMON)

    u["keep"] = (
        ~u["is_etf"] & ~u["is_test"] & ~bad_symbol & ~nasdaq_suffix & ~bad_name
        & u["exchange"].isin(["NASDAQ", "NYSE", "NYSE American"])
    )
    u["nyse_american"] = u["exchange"] == "NYSE American"
    u["smg_exchange_ok"] = u["exchange"].isin(config.ALLOWED_EXCHANGES) | (
        u["nyse_american"] & config.ALLOW_NYSE_AMERICAN
    )
    u["is_adr"] = u["name"].str.contains(r"depositary", case=False)
    # Yahoo writes class shares with a dash: BRK.B -> BRK-B
    u["yahoo"] = u["ticker"].str.replace(".", "-", regex=False)

    print(f"Raw listings: {total}")
    print(f"  ETFs: {u['is_etf'].sum()}, test issues: {u['is_test'].sum()}")
    print(f"  warrants/units/rights/preferreds/notes by symbol or name: {(bad_symbol | nasdaq_suffix | bad_name).sum()}")
    print(f"  not Nasdaq/NYSE/NYSE American: {(~u['exchange'].isin(['NASDAQ','NYSE','NYSE American'])).sum()}")

    u = u[u["keep"]].drop(columns="keep").reset_index(drop=True)
    # Nov 2 (3 AM run): otherlisted.txt came back nearly empty, so the universe had no NYSE stocks at all.
    if (u["exchange"] == "NYSE").sum() < 1000:
        raise RuntimeError(f"only {(u['exchange'] == 'NYSE').sum()} NYSE stocks in the symbol files: download looks incomplete")
    print(f"Common stocks kept: {len(u)}")
    print(u["exchange"].value_counts().to_string())
    u.to_parquet(config.DATA / "universe.parquet")
    return u


if __name__ == "__main__":
    build()
