"""
Backtester for the SMG short strategy.

Fill models (your SMG history decides which one is real):
  "close": order placed after the close on signal day T fills at T's CLOSE.
           66 of your 67 SMG fills match this. Exit = cover after the close on
           T+1, fills at T+1's close.
  "open":  your original assumption. Entry at T+1's open, exit at T+2's open.

Intraday stop and target exits are tested as separate variants because we do
not know yet whether a lunch-time cover in SMG fills at the live price or at
that day's close.

Everything in percent returns AND in dollars with your sizing rules:
  standard: shares = $350 / (cover - entry), cover = 1% above the signal day's high,
            position capped at 5% of the account, at least 10 shares
  parabolic (up 100%+ in 5 days): shares = $250 / entry
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

DILUTION_FORMS = {"S-3", "S-3/A", "F-3", "F-3/A", "S-3ASR", "F-3ASR", "S-1", "S-1/A", "F-1", "F-1/A",
                  "424B1", "424B2", "424B3", "424B4", "424B5", "424B7"}
NEWS_FORMS = {"8-K", "8-K/A", "6-K", "6-K/A"}
PERIODIC_FORMS = {"10-Q", "10-K", "20-F", "40-F"}


# ---------------------------------------------------------------- data
def load_features():
    f = pd.read_parquet(config.DATA / "features.parquet")
    f = f.sort_values(["yahoo", "date"]).reset_index(drop=True)
    g = f.groupby("yahoo")
    # forward-looking columns used ONLY to score trades, never to pick them
    for k in (1, 2, 3):
        for c in ("open", "high", "low", "close"):
            f[f"{c}_t{k}"] = g[c].shift(-k)
        f[f"raw_open_t{k}"] = g["raw_open"].shift(-k)
        f[f"date_t{k}"] = g["date"].shift(-k)
    f["prev_high"] = g["high"].shift(1)
    f["low_10d"] = g["low"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).min())
    f["first_open"] = g["open"].transform("first")
    return f


def add_filing_flags(c):
    """Filing-based flags for candidate rows (dilution tools, 8-K/6-K news proxy, earnings proxy)."""
    fil = pd.read_parquet(config.DATA / "edgar_filings.parquet")
    fil = fil[fil["cik"].isin(set(c["cik"].dropna().astype(int)))]
    out = {"dilution_12m": [], "filing_news": [], "filing_periodic": [], "filing_forms": []}
    by_cik = {k: v for k, v in fil.groupby("cik")}
    for cik, d in zip(c["cik"], c["date"]):
        fl = by_cik.get(int(cik)) if pd.notna(cik) else None
        if fl is None:
            for k in out:
                out[k].append(False if k != "filing_forms" else "")
            continue
        # dilution tools on file: anything in the past 365 days up to the signal day
        dil = fl[(fl["filing_date"] <= d) & (fl["filing_date"] > d - pd.Timedelta(days=365))
                 & fl["form"].isin(DILUTION_FORMS)]
        # news-type filings visible by order time: accepted after 4 PM the prior business day through day T
        start = (d - pd.tseries.offsets.BDay(1)).replace(hour=16)
        end = d.replace(hour=15, minute=30)           # order time: 2:30 PM Central
        acc = fl["accepted_ny"]
        recent = fl[(acc >= start) & (acc <= end)]
        out["dilution_12m"].append(len(dil) > 0)
        out["filing_news"].append(recent["form"].isin(NEWS_FORMS).any())
        out["filing_periodic"].append(recent["form"].isin(PERIODIC_FORMS).any())
        out["filing_forms"].append(",".join(sorted(set(recent["form"]))))
    for k, v in out.items():
        c[k] = v
    return c


def apply_snapshot(w):
    """
    Replace end-of-day numbers with what you could see at 2:30 PM Central (3:30 PM NY).
    Entry still happens at the close (that is how SMG fills).
    """
    s = pd.read_parquet(config.DATA / "snapshots.parquet")
    s = s[s["snap_complete"]]
    w = w.merge(s[["yahoo", "date", "snap_price", "snap_high", "snap_low", "snap_volume"]],
                on=["yahoo", "date"], how="inner")
    w["close_eod"] = w["close"]                   # the real fill price, kept for the trade
    w["ret_eod"], w["fade_eod"] = w["ret"], w["fade_ratio"]
    pc, sp, sh = w["prev_close"], w["snap_price"], w["snap_high"]
    w["ret"] = sp / pc - 1
    run = sh - pc
    w["fade_ratio"] = np.where(run > 0, (sh - sp) / run, np.nan)
    w["fade_fail_price"] = pc + config.FADE_FAIL_FRACTION * run
    body = (sp - w["open"]).abs()
    w["wick_body"] = (sh - np.maximum(w["open"], sp)) / np.maximum(body, 0.01 * sp)
    w["red_day"] = sp < pc
    w["lower_high"] = sh < w["prev_high"]
    w["dist_ma20"] = (1 + w["dist_ma20"]) * sp / w["close"] - 1
    w["vol_ratio30"] = w["snap_volume"] / w["vol_avg30"]   # partial day: understates the real ratio
    w["raw_snap_price"] = sp * w["split_factor_after"]
    w["high"] = sh                                 # cover price is set off the high you can see
    return w


def candidates(f, top_n=config.TOP_GAINERS_PER_DAY, model="snap"):
    """
    Each day's top gainers that pass SMG's hard rules.
    model "snap": ranked and filtered on the 2:30 PM Central snapshot (realistic).
    model "close": ranked on the final close (hindsight, for comparison only).
    """
    w = f[(f["date"] >= config.BACKTEST_START) & f["close_t1"].notna()].copy()
    if model == "snap":
        w = apply_snapshot(w)
    rules = (
        w["smg_exchange_ok"].fillna(False).astype(bool)
        & (w["ret"] >= config.MIN_GAIN_PCT)
        & (w["est_market_cap"] >= config.MIN_MARKET_CAP)
    )
    if model == "snap":
        rules &= (w["raw_snap_price"] >= config.MIN_PRICE) & (w["prev_raw_close"] >= config.MIN_PRICE)
    elif model == "close":
        # trade day = T. Price rule checks T-1 and T.
        rules &= (w["raw_close"] >= config.MIN_PRICE) & (w["prev_raw_close"] >= config.MIN_PRICE)
    else:
        # trade day = T+1. Price rule checks T and T+1 (open is the first T+1 price we see).
        rules &= (w["raw_close"] >= config.MIN_PRICE) & (w["raw_open_t1"] >= config.MIN_PRICE)
    w = w[rules]
    w["rank"] = w.groupby("date")["ret"].rank(ascending=False, method="first")
    return w[w["rank"] <= top_n].copy()


def random_eligible(f, n, seed=0, model="close"):
    """Random SMG-eligible stock-days (any return), the 'dumb luck' baseline."""
    w = f[(f["date"] >= config.BACKTEST_START) & f["close_t1"].notna()
          & f["smg_exchange_ok"].fillna(False).astype(bool)
          & (f["raw_close"] >= config.MIN_PRICE) & (f["prev_raw_close"] >= config.MIN_PRICE)
          & (f["est_market_cap"] >= config.MIN_MARKET_CAP)]
    return w.sample(n=min(n, len(w)), random_state=seed).copy()


# ---------------------------------------------------------------- signals and score
def add_signals(c):
    c["sig_fade"] = c["fade_ratio"] >= config.FADE_RATIO_MIN
    c["sig_reversal"] = (c["wick_body"] >= config.WICK_TO_BODY_MIN) | (c["high"] < c["prev_high"]) & (c["ret"] > 0)
    c["sig_no_sector"] = ~c["sector_move"].fillna(False).astype(bool)
    c["sig_rsi_hot"] = c["rsi14"] > config.RSI_HOT
    c["sig_stretched"] = c["dist_ma20"] > config.ABOVE_MA20_HOT
    c["sig_dilution"] = c["dilution_12m"]
    c["sig_multiday"] = (c["up_streak"] >= 2) & (c["chg_5d"] >= 0.30)
    # IPO price is not in free data. First-day OPEN is the proxy (usually ABOVE the IPO price,
    # so "well above" here is a stricter test than your rule).
    c["sig_new_listing"] = (c["listing_age"].between(1, config.NEW_LISTING_DAYS)
                            & (c["close"] >= 1.3 * c["first_open"]))
    if "news_kill" in c:
        has_news = c["news_checked"].fillna(False).astype(bool)
        c["sig_no_news"] = has_news & ~c["news_kill"].fillna(False).astype(bool) & ~c["filing_periodic"]
    else:
        c["sig_no_news"] = ~c["filing_news"] & ~c["filing_periodic"]
    c["sig_no_filing"] = ~c["filing_news"] & ~c["filing_periodic"]

    # SMG Rule 3: thin stocks may be liquidated. Volume test only (spike days all have huge ranges).
    c["rule3_flag"] = c["raw_vol_avg30"] < config.RULE3_MIN_AVG_VOLUME

    pts = ["sig_no_news", "sig_fade", "sig_reversal", "sig_dilution", "sig_new_listing",
           "sig_rsi_hot", "sig_stretched", "sig_no_sector", "sig_multiday"]
    c["score"] = c[pts].astype(int).sum(axis=1)

    # parabolic checklist, 4 of 6
    c["is_parabolic"] = c["chg_5d"] >= config.PARABOLIC_WEEK_GAIN
    checks = pd.DataFrame({
        "far_below_high": c["close"] <= (1 - config.PARABOLIC_CLOSE_BELOW_HIGH) * c["high"],
        "lower_high_or_red": c["lower_high"] | c["red_day"],
        "volume_10x": c["vol_ratio30"] >= config.PARABOLIC_VOLUME_MULT,
        "dilution": c["dilution_12m"],
        "reverse_split": c["reverse_split_12m"].fillna(False).astype(bool),
        "no_catalyst": c["sig_no_news"],
    })
    c["parabolic_checks"] = checks.astype(int).sum(axis=1)
    c["sig_parabolic_top"] = c["is_parabolic"] & (c["parabolic_checks"] >= config.PARABOLIC_CHECKS_NEEDED)
    return c


# ---------------------------------------------------------------- trade simulation
def simulate(c, model="close", exit_rule="close_t1"):
    """
    Add entry, exit, return and dollar P&L columns for one fill model + exit rule.
    Short return = (entry - exit) / entry.
    """
    t = c.copy()
    if model in ("close", "snap"):
        t["entry"] = t["close_eod"] if "close_eod" in t else t["close"]
        nxt = "t1"                    # the day after entry
    else:
        t["entry"] = t["open_t1"]
        nxt = "t1"                    # entry day itself is t1 for the open model
    t["cover_price"] = t["high"] * 1.01        # just above the signal day's high
    t["target1"] = t["prev_close"]              # gap fill
    t["target2"] = t["low_10d"]

    h, l, cl = t[f"high_{nxt}"], t[f"low_{nxt}"], t[f"close_{nxt}"]
    if exit_rule == "close_t1":
        t["exit"] = cl
    elif exit_rule == "open_t2":
        t["exit"] = t["open_t2"] if model == "open" else t["open_t2"]
    elif exit_rule == "stop":                   # manual cover touched -> fill at cover price
        hit = h >= t["cover_price"]
        if model in ("close", "snap"):
            # the next day can GAP above the cover price: you would fill at the open, not the cover
            fill = np.maximum(t["cover_price"], t["open_t1"])
        else:
            fill = t["cover_price"]
        t["exit"] = np.where(hit, fill, cl)
    elif exit_rule == "stop_worst":             # same but filled at the day's high
        hit = h >= t["cover_price"]
        t["exit"] = np.where(hit, h, cl)
    elif exit_rule == "target1":                # stop first (conservative), else target 1, else close
        stop = h >= t["cover_price"]
        tgt = l <= t["target1"]
        t["exit"] = np.where(stop, np.maximum(t["cover_price"], t["open_t1"]),
                             np.where(tgt, np.minimum(t["target1"], t["open_t1"]), cl))
    elif exit_rule == "hold3":                  # hold to the close of the 3rd day after entry
        t["exit"] = t["close_t3"] if model == "close" else t["close_t3"]
    t = t[t["exit"].notna() & t["entry"].notna()]

    t["ret_short"] = (t["entry"] - t["exit"]) / t["entry"]
    # sizing
    risk_per_share = (t["cover_price"] - t["entry"]).clip(lower=0.01 * t["entry"])
    std_shares = np.floor(config.RISK_PER_TRADE / risk_per_share)
    cap = np.floor(config.MAX_POSITION_PCT * config.ACCOUNT_SIZE / t["entry"])
    std_shares = np.minimum(std_shares, cap)
    para_shares = np.floor(config.PARABOLIC_DOLLARS / t["entry"])
    t["shares"] = np.where(t["is_parabolic"], para_shares, std_shares)
    t["shares"] = np.maximum(t["shares"], config.MIN_SHORT_SHARES)
    t["pnl"] = t["shares"] * (t["entry"] - t["exit"]) - 2 * config.COMMISSION_PER_TRADE
    # equal-dollar version ($5,000 per trade) so sizing quirks don't hide the signal
    t["pnl_5k"] = 5000 * t["ret_short"] - 2 * config.COMMISSION_PER_TRADE
    return t


def pick_daily(t, max_per_day=config.MAX_OPEN_SHORTS, by="score"):
    """Respect the max-open-shorts rule: keep the best `max_per_day` signals each day."""
    key = [by, "ret"] if by in t else ["ret"]
    return t.sort_values(key, ascending=False).groupby("date").head(max_per_day)


# ---------------------------------------------------------------- reporting
def stats(t, label):
    n = len(t)
    if n == 0:
        return {"rule": label, "trades": 0}
    wins, losses = t[t["pnl_5k"] > 0], t[t["pnl_5k"] <= 0]
    daily = t.groupby("date")["pnl"].sum().sort_index().cumsum()
    dd = (daily - daily.cummax()).min()
    r = t["ret_short"]
    total = t["pnl"].sum()
    top5 = t["pnl"].nlargest(5).sum()
    return {
        "rule": label,
        "trades": n,
        "win_rate": (t["ret_short"] > 0).mean(),
        "avg_ret": r.mean(),
        "median_ret": r.median(),
        "t_stat": r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan,
        "avg_win_5k": wins["pnl_5k"].mean(),
        "avg_loss_5k": losses["pnl_5k"].mean(),
        "expect_5k": t["pnl_5k"].mean(),
        "total_pnl_sized": total,
        "max_dd_sized": dd,
        "worst_ret": r.min(),
        "worst_pnl_sized": t["pnl"].min(),
        "top5_share": top5 / total if total > 0 else np.nan,
        "unreliable": n < 30,
    }
