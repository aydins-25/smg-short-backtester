"""
Stage 2: run the backtest and write a report.

Run:  .venv/bin/python run_backtest.py
Output: output/backtest_YYYY-MM-DD.txt and output/backtest_trades.parquet
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import backtest as bt
import config

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)


def attach_news(c):
    p = config.DATA / "news_history.parquet"
    if not p.exists():
        return c
    n = pd.read_parquet(p)
    n["date"] = pd.to_datetime(n["date"])
    n["news_checked"] = True
    c = c.merge(n, on=["ticker", "date"], how="left")
    return c


def rule_sets(c):
    """Each filter alone, then combinations. Kept short on purpose (fewer rules = less overfitting)."""
    s = {
        "BASELINE all eligible top gainers": pd.Series(True, index=c.index),
        "fade >= 0.25": c["sig_fade"],
        "reversal candle (wick or lower high)": c["sig_reversal"],
        "fade OR reversal": c["sig_fade"] | c["sig_reversal"],
        "no sector move": c["sig_no_sector"],
        "no 8-K/6-K/earnings filing": c["sig_no_filing"],
        "RSI > 75": c["sig_rsi_hot"],
        ">30% above 20-day avg": c["sig_stretched"],
        "dilution on file": c["sig_dilution"],
        "multi-day run": c["sig_multiday"],
        "new listing (<60 days) well above first open": c["sig_new_listing"],
        "fade + no sector + no filing": c["sig_fade"] & c["sig_no_sector"] & c["sig_no_filing"],
        "parabolic topping (4 of 6)": c["sig_parabolic_top"],
        "score >= 4": c["score"] >= 4,
        "score >= 5": c["score"] >= 5,
        "score >= 6": c["score"] >= 6,
    }
    ok = ~c["rule3_flag"]
    s["RULE3-SAFE baseline (30d avg vol >= 100k)"] = ok
    s["RULE3-SAFE fade >= 0.25"] = ok & c["sig_fade"]
    s["RULE3-SAFE fade + no sector + no filing"] = ok & c["sig_fade"] & c["sig_no_sector"] & c["sig_no_filing"]
    s["RULE3-SAFE score >= 4"] = ok & (c["score"] >= 4)
    if "news_checked" in c:
        nc = c["news_checked"].fillna(False).astype(bool)
        s["NEWS CHECKED: baseline"] = nc
        s["NEWS CHECKED: no kill headline"] = nc & c["sig_no_news"]
        s["NEWS CHECKED: kill headline present"] = nc & c["news_kill"].fillna(False).astype(bool)
        s["NEWS CHECKED: fade + no news + no sector"] = nc & c["sig_fade"] & c["sig_no_news"] & c["sig_no_sector"]
        s["NEWS CHECKED: RULE3-SAFE fade + no news"] = nc & ok & c["sig_fade"] & c["sig_no_news"]
    return s


def table(c, model, exit_rule, split=True):
    t = bt.simulate(c, model=model, exit_rule=exit_rule)
    rows = []
    for name, mask in rule_sets(t).items():
        sub = t[mask.reindex(t.index).fillna(False).astype(bool)]
        if split:
            ins = sub[sub["date"] < config.OUT_OF_SAMPLE_START]
            oos = sub[sub["date"] >= config.OUT_OF_SAMPLE_START]
            a, b = bt.stats(ins, name), bt.stats(oos, name)
            rows.append({"rule": name, "IS_n": a["trades"], "IS_avg": a.get("avg_ret"), "IS_med_avg": a.get("median_ret"),
                         "IS_win": a.get("win_rate"), "IS_t": a.get("t_stat"), "OOS_n": b["trades"],
                         "OOS_avg": b.get("avg_ret"), "OOS_med_avg": b.get("median_ret"),
                         "OOS_win": b.get("win_rate"), "OOS_t": b.get("t_stat")})
    return pd.DataFrame(rows), t


def fmt(df):
    d = df.copy()
    for col in d.columns:
        if col.endswith("_avg") or col in ("avg_ret", "median_ret", "worst_ret"):
            d[col] = (d[col] * 100).map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "")
        elif col.endswith("_win") or col in ("win_rate", "top5_share"):
            d[col] = (d[col] * 100).map(lambda x: f"{x:.0f}%" if pd.notna(x) else "")
        elif col.endswith("_t") or col == "t_stat":
            d[col] = d[col].map(lambda x: f"{x:+.1f}" if pd.notna(x) else "")
    return d.to_string(index=False)


def main():
    out = []
    p = lambda *a: out.append(" ".join(str(x) for x in a))

    f = bt.load_features()

    def prep(model):
        c = bt.candidates(f, model=model)
        c = bt.add_filing_flags(c)
        c = attach_news(c)
        return bt.add_signals(c)

    c = prep("snap")
    nc = c["news_checked"].fillna(False).mean() if "news_checked" in c else 0
    p(f"Backtest run {date.today()}  window {config.BACKTEST_START} to {c['date'].max().date()}")
    p(f"In-sample (IS) before {config.OUT_OF_SAMPLE_START}, out-of-sample (OOS) from then on.")
    p(f"Candidates: {len(c)} (top {config.TOP_GAINERS_PER_DAY} eligible gainers per day, up 10%+ at 2:30 PM Central)."
      f" Google News checked for {nc:.0%} of them.")
    p("Returns are per trade for a SHORT, before commissions. _med = median. t above 2 = unlikely to be luck.")
    p("SMG fills every order at the 3 PM Central close, so intraday stops and targets are not testable or usable.")
    p("")

    for model, exit_rule, title, cc in [
        ("snap", "close_t1", "REALISTIC: screen at 2:30 PM Central, short at the close, cover at next day's close", c),
        ("snap", "hold3", "REALISTIC, but hold 3 days before covering", c),
        ("close", "close_t1", "HINDSIGHT (for comparison only): screen on the final close, same fills", prep("close")),
    ]:
        tab, _ = table(cc, model, exit_rule)
        p("=" * 110)
        p(title)
        p(fmt(tab))
        p("")

    # random baseline
    r = bt.random_eligible(f, n=len(c), seed=1)
    r = bt.add_filing_flags(r)
    r = bt.add_signals(r)
    rt = bt.simulate(r, "close", "close_t1")
    s = bt.stats(rt, "random")
    p("=" * 110)
    p(f"RANDOM eligible stock-days, Model A: n={s['trades']} avg {s['avg_ret']*100:+.2f}%  win {s['win_rate']:.0%}  t {s['t_stat']:+.1f}")
    p("")

    # full-detail stats for the main rules with YOUR sizing, max 4 shorts per day
    p("=" * 110)
    p("PORTFOLIO VIEW, realistic model, your sizing ($350 risk to a cover 1% above the high, 5% cap, parabolic $250), max 4/day by score")
    t = bt.simulate(c, "snap", "close_t1")
    rows = []
    for name, mask in rule_sets(t).items():
        sub = bt.pick_daily(t[mask.reindex(t.index).fillna(False).astype(bool)])
        rows.append(bt.stats(sub, name))
    d = pd.DataFrame(rows)[["rule", "trades", "win_rate", "avg_ret", "expect_5k", "avg_win_5k", "avg_loss_5k",
                            "total_pnl_sized", "max_dd_sized", "worst_ret", "top5_share", "unreliable"]]
    for col in ["expect_5k", "avg_win_5k", "avg_loss_5k", "total_pnl_sized", "max_dd_sized"]:
        d[col] = d[col].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "")
    p(fmt(d))
    p("expect_5k / avg_win_5k / avg_loss_5k use a flat $5,000 per trade so you can compare rules fairly.")
    p("")

    t.to_parquet(config.OUTPUT / "backtest_trades.parquet")
    text = "\n".join(out)
    path = config.OUTPUT / f"backtest_{date.today()}.txt"
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
