"""
Research: test alternative short setups against the realistic model
(signal at 2:30 PM Central snapshot, short at the close, cover at next close).

Discipline against overfitting:
- every setup is written down here BEFORE looking at its out-of-sample numbers
- a setup only "passes" if it beats the baseline in-sample AND out-of-sample
- results on fewer than 30 trades are flagged

Run: .venv/bin/python research.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import backtest as bt
import config

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)


def universe():
    f = bt.load_features()
    g = f.groupby("yahoo")
    f["prior_run_5d"] = g["close"].shift(1) / g["close"].shift(6) - 1      # run BEFORE today
    f["ret_prev"] = g["ret"].shift(1)                                        # yesterday's return
    f["max_ret_3d_prev"] = g["ret"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).max())
    w = f[(f["date"] >= config.BACKTEST_START) & f["close_t1"].notna()].copy()
    w = bt.apply_snapshot(w)
    elig = (w["smg_exchange_ok"].fillna(False).astype(bool)
            & (w["est_market_cap"] >= config.MIN_MARKET_CAP)
            & (w["raw_snap_price"] >= config.MIN_PRICE) & (w["prev_raw_close"] >= config.MIN_PRICE))
    w = w[elig].copy()
    w["gap_open"] = w["open"] / w["prev_close"] - 1
    w["rule3_ok"] = w["raw_vol_avg30"] >= config.RULE3_MIN_AVG_VOLUME
    w["entry"] = w["close_eod"]
    w["ret_short"] = (w["close_eod"] - w["close_t1"]) / w["close_eod"]
    return w


def row(name, x):
    out = {"setup": name}
    for tag, part in (("IS", x[x["date"] < config.OUT_OF_SAMPLE_START]),
                      ("OOS", x[x["date"] >= config.OUT_OF_SAMPLE_START])):
        r = part["ret_short"]
        n = len(r)
        out[f"{tag}_n"] = n
        out[f"{tag}_avg"] = r.mean() if n else np.nan
        out[f"{tag}_med"] = r.median() if n else np.nan
        out[f"{tag}_cap30"] = r.clip(lower=-0.30).mean() if n else np.nan   # average if losses were capped at -30%
        out[f"{tag}_win"] = (r > 0).mean() if n else np.nan
        out[f"{tag}_t"] = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan
        out[f"{tag}_blowup"] = (r < -0.30).mean() if n else np.nan
    return out


def main():
    w = universe()
    spike = w["ret"] >= 0.10                              # up 10%+ at 2:30 PM
    fade = w["fade_ratio"] >= 0.25
    red_now = w["snap_price"] < w["prev_close"]
    below_open = w["snap_price"] < w["open"]
    S = {
        # reference points
        "A0 any spike >=10% (no top-20 cap)": spike,
        "A1 spike + fade >=0.25 (current best)": spike & fade,
        # fade strength
        "B1 spike + fade 0.25-0.50": spike & w["fade_ratio"].between(0.25, 0.5, inclusive="left"),
        "B2 spike + fade 0.50-0.75": spike & w["fade_ratio"].between(0.5, 0.75, inclusive="left"),
        "B3 spike + fade >=0.75": spike & (w["fade_ratio"] >= 0.75),
        # spike size
        "C1 gain 10-20% + fade": w["ret"].between(0.10, 0.20, inclusive="left") & fade,
        "C2 gain 20-40% + fade": w["ret"].between(0.20, 0.40, inclusive="left") & fade,
        "C3 gain 40-100% + fade": w["ret"].between(0.40, 1.00, inclusive="left") & fade,
        "C4 gain 100%+ + fade": (w["ret"] >= 1.0) & fade,
        # first red day after a run (your screen never sees these: they are not gainers today)
        "D1 first red day: yesterday +30%+, red at 2:30": (w["ret_prev"] >= 0.30) & red_now,
        "D2 first red day: yesterday +30%+, red AND below open": (w["ret_prev"] >= 0.30) & red_now & below_open,
        "D3 day after spike, still up but below open": (w["ret_prev"] >= 0.30) & ~red_now & below_open,
        "D4 any +30% day in last 3, red at 2:30": (w["max_ret_3d_prev"] >= 0.30) & red_now,
        # gap and fade
        "E1 gap up 15%+ at open, below open at 2:30": (w["gap_open"] >= 0.15) & below_open,
        "E2 gap up 15%+, below open, still green": (w["gap_open"] >= 0.15) & below_open & ~red_now,
        # extension before today (the blowup pattern)
        "F1 spike + fade, NOT extended (prior 5d < +30%)": spike & fade & (w["prior_run_5d"] < 0.30),
        "F2 spike + fade, extended (prior 5d >= +30%)": spike & fade & (w["prior_run_5d"] >= 0.30),
        # size and liquidity
        "G1 spike + fade, mcap < $100M": spike & fade & (w["est_market_cap"] < 1e8),
        "G2 spike + fade, mcap $100M-$1B": spike & fade & w["est_market_cap"].between(1e8, 1e9),
        "G3 spike + fade, mcap > $1B": spike & fade & (w["est_market_cap"] > 1e9),
        "G4 spike + fade, Rule 3 safe": spike & fade & w["rule3_ok"],
        "G5 spike + fade, price >= $10": spike & fade & (w["raw_snap_price"] >= 10),
        "G6 spike + fade, price $3-$10": spike & fade & (w["raw_snap_price"] < 10),
        # volume
        "H1 spike + fade, volume >= 5x avg by 2:30": spike & fade & (w["vol_ratio30"] >= 5),
        "H2 spike + fade, volume < 5x avg by 2:30": spike & fade & (w["vol_ratio30"] < 5),
    }
    rows = [row(k, w[m.fillna(False)]) for k, m in S.items()]
    d = pd.DataFrame(rows)
    show = d.copy()
    for c in show.columns:
        if any(c.endswith(s) for s in ("_avg", "_med", "_cap30", "_win", "_blowup")):
            show[c] = (show[c] * 100).map(lambda v: f"{v:+.2f}" if pd.notna(v) else "")
        elif c.endswith("_t"):
            show[c] = show[c].map(lambda v: f"{v:+.1f}" if pd.notna(v) else "")
    print(show.to_string(index=False))
    d.to_csv(config.OUTPUT / "research_setups.csv", index=False)
    w.to_parquet(config.DATA / "research_universe.parquet")


if __name__ == "__main__":
    main()
