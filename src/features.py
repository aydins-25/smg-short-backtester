"""
Compute the per-stock, per-day numbers the screen and backtest need.

Input:  data/prices.parquet, data/splits.parquet, data/universe.parquet,
        data/edgar_companies.parquet (industry codes)
Output: data/features.parquet

All price math uses split-adjusted prices (so returns are right across splits).
The SMG $3 rule uses raw_* prices (what actually traded that day).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def rsi(close, n=14):
    """Wilder's RSI. Above 70-75 = 'overbought' by the usual convention."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def per_ticker(g):
    g = g.sort_values("date").copy()
    c, o, h, l, v = g["close"], g["open"], g["high"], g["low"], g["volume"]
    pc = c.shift(1)
    g["prev_close"] = pc
    g["prev_raw_close"] = g["raw_close"].shift(1)
    g["ret"] = c / pc - 1
    g["gap"] = o / pc - 1
    g["intraday_ret"] = c / o - 1

    # Fade ratio: how much of the day's gain was given back.
    # 0 = closed at the high, 1 = gave back the whole move. Only defined when high > prev close.
    run = h - pc
    g["fade_ratio"] = np.where(run > 0, (h - c) / run, np.nan)
    g["fade_fail_price"] = pc + config.FADE_FAIL_FRACTION * run
    rng = h - l
    g["close_loc"] = np.where(rng > 0, (c - l) / rng, 0.5)   # 0 = closed at low, 1 = at high
    g["day_range"] = rng / pc

    # Candle shape: upper wick vs body. A long upper wick = buyers pushed up, sellers slammed it.
    body = (c - o).abs()
    upper = h - np.maximum(o, c)
    g["wick_body"] = upper / np.maximum(body, 0.01 * c)   # floor the body so doji candles don't divide by ~0
    g["red_day"] = c < pc
    g["lower_high"] = h < h.shift(1)

    # Volume vs PRIOR averages (today excluded, so a spike day doesn't inflate its own average)
    g["vol_avg20"] = v.shift(1).rolling(20, min_periods=10).mean()
    g["vol_avg30"] = v.shift(1).rolling(30, min_periods=15).mean()
    g["vol_ratio20"] = v / g["vol_avg20"]
    g["vol_ratio30"] = v / g["vol_avg30"]
    g["dollar_vol_avg20"] = (c * v).shift(1).rolling(20, min_periods=10).mean()
    # Rule 3 uses raw (unadjusted) shares traded
    g["raw_vol_avg30"] = g["raw_volume"].shift(1).rolling(30, min_periods=15).mean()

    g["rsi14"] = rsi(c)
    for n in (20, 50, 200):
        ma = c.rolling(n, min_periods=n).mean()
        g[f"dist_ma{n}"] = c / ma - 1
    g["chg_5d"] = c / c.shift(5) - 1
    g["chg_21d"] = c / c.shift(21) - 1
    g["max_high_5d"] = h.rolling(5, min_periods=1).max()
    # up days in a row, counting today
    up = (c > pc).astype(int)
    g["up_streak"] = up.groupby((up == 0).cumsum()).cumsum()

    # Listing age in trading days since the first bar we have.
    g["bar_num"] = np.arange(len(g))
    return g


def build():
    p = pd.read_parquet(config.DATA / "prices.parquet")
    u = pd.read_parquet(config.DATA / "universe.parquet")
    u["delist_date"] = pd.NaT
    dl_path = config.DATA / "universe_delisted.parquet"
    if dl_path.exists():
        # delisted stocks: SMG-eligible only before their Form 25 date
        dl = pd.read_parquet(dl_path)
        dl = dl.assign(nyse_american=False, smg_exchange_ok=True, is_adr=False)
        u = pd.concat([u, dl[["ticker", "yahoo", "name", "exchange", "delist_date",
                              "nyse_american", "smg_exchange_ok", "is_adr"]]], ignore_index=True)
    first_global = p["date"].min()

    f = pd.concat([per_ticker(g) for _, g in p.groupby("yahoo")], ignore_index=True)

    # Listing date: first bar, unless it is the first day of our data (then it listed earlier)
    first = f.groupby("yahoo")["date"].transform("min")
    f["first_trade"] = first.where(first > first_global + pd.Timedelta(days=5))
    f["listing_age"] = np.where(f["first_trade"].notna(), f["bar_num"], np.nan)  # trading days since day one
    f["is_new_listing"] = f["listing_age"] < config.NEW_LISTING_DAYS

    # Reverse split in the past 12 months (ratio < 1 means fewer shares, e.g. 1-for-16 = 0.0625)
    s = pd.read_parquet(config.DATA / "splits.parquet")
    rs = s[s["split"] < 1].sort_values("date")
    f = f.sort_values("date")
    last_rs = pd.merge_asof(
        f[["yahoo", "date"]], rs.rename(columns={"date": "rs_date"})[["yahoo", "rs_date", "split"]],
        left_on="date", right_on="rs_date", by="yahoo", direction="backward",
    )
    f["last_reverse_split"] = last_rs["rs_date"].values
    f["reverse_split_12m"] = (f["date"] - f["last_reverse_split"]).dt.days.le(365)

    # Attach exchange, name, industry
    f = f.merge(u[["yahoo", "ticker", "name", "exchange", "nyse_american", "smg_exchange_ok", "is_adr", "delist_date"]],
                on="yahoo", how="left")
    f["smg_exchange_ok"] = f["smg_exchange_ok"] & ~(f["date"] >= f["delist_date"])
    comp_path = config.DATA / "edgar_companies.parquet"
    if comp_path.exists():
        tc = pd.read_parquet(config.DATA / "ticker_cik.parquet")
        if dl_path.exists():
            tc = pd.concat([tc, pd.read_parquet(dl_path)[["ticker", "cik"]]], ignore_index=True)
        comp = pd.read_parquet(comp_path)
        f = f.merge(tc, on="ticker", how="left").merge(comp[["cik", "sic", "sic_desc"]], on="cik", how="left")
    else:
        f["cik"], f["sic"], f["sic_desc"] = np.nan, "", ""

    f = add_peer_moves(f)
    f = f.sort_values(["yahoo", "date"]).reset_index(drop=True)
    f.to_parquet(config.DATA / "features.parquet")
    return f


def add_peer_moves(f):
    """
    Sector check. Peers = other stocks with the same 4-digit SIC industry code.
    If fewer than 5 peers trade that day, fall back to the 2-digit code (broader sector).
    Peer move = median return of the peers, with the stock itself LEFT OUT
    (otherwise a 50% spike in a 4-stock industry drags its own "peer" number up).
    Exact leave-one-out is only computed for spike rows (ret >= MIN_GAIN_PCT), which
    and 5%+ movers. Other rows get NaN.
    Also stores the whole-market median return that day (macro moves).
    """
    f["sic"] = f["sic"].fillna("").astype(str)
    f["sic2"] = f["sic"].str[:2]
    f["mkt_median_ret"] = f.groupby("date")["ret"].transform("median")
    f["peer_ret"], f["peer_n"], f["peer_level"] = np.nan, 0, "none"

    # 5%+ movers, so smaller rotation-day moves (like HRB, LEGN on Oct 14) get a peer check too
    spikes = f.index[(f["ret"] >= 0.05) & (f["sic"] != "")]
    valid = f[f["ret"].notna() & (f["sic"] != "")]
    groups4 = valid.groupby(["date", "sic"])["ret"].apply(list).to_dict()
    groups2 = valid.groupby(["date", "sic2"])["ret"].apply(list).to_dict()
    for i in spikes:
        d, own = f.at[i, "date"], f.at[i, "ret"]
        for level, key, groups in (("SIC4", f.at[i, "sic"], groups4), ("SIC2", f.at[i, "sic2"], groups2)):
            rets = list(groups.get((d, key), []))
            if own in rets:
                rets.remove(own)
            if len(rets) >= 5 or level == "SIC2":
                if rets:
                    f.at[i, "peer_ret"] = float(np.median(rets))
                    f.at[i, "peer_n"] = len(rets)
                    f.at[i, "peer_level"] = level
                break
    f["sector_move"] = (
        (f["peer_ret"] >= config.SECTOR_MOVE_MIN_PEER_GAIN)
        & (f["peer_ret"] >= config.SECTOR_MOVE_RATIO * f["ret"])
    )
    return f


if __name__ == "__main__":
    f = build()
    print(f"{len(f):,} rows, {f['yahoo'].nunique()} tickers")
