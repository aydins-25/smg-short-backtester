"""
Stage 3: daily short scanner (strategy V2).

Run it between 2:00 and 2:45 PM Central on a trading day:
    .venv/bin/python run_scan.py
You can run it after the close too (final numbers), or any time to test.

What it does:
1. Pulls live quotes for every Nasdaq/NYSE stock (Nasdaq screener, ~3 seconds).
2. Gets today's intraday bars + 1 year of daily history for every stock up 3%+.
3. Applies SMG hard rules, then the two V2 setups:
     A spike-fade-volume: up 10%+, fade >= 0.25, volume so far >= 5x 30-day average
     B gap-fade-volume:   opened 15%+ up, now below the open, volume >= 5x
4. Checks news (Google News + Yahoo), fresh SEC filings, earnings calendar.
5. Ranks survivors, prints 0 to 4 picks (SIT OUT if none) with a full trade plan,
   every excluded gainer with its reason, tomorrow's macro events, and your checklist.
Output: output/scans/scan_YYYY-MM-DD_HHMM.txt and .csv
"""
import math
import time
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config
import live
import news
import odds
import tracker

pd.set_option("display.width", 250)
BACKTEST_NOTE = ("V3 backtest (Oct 2025 to Oct 2026, 2:30 PM signal, short at close, cover next close, 332 trades): "
                 "49% fell 5%+ next day, 35% fell 10%+, 15% rose 10%+ against you. Average short +5.3%, median +4.7%.")


def clean(text):
    """Report style: no em dashes, semicolons, hashtags or asterisks."""
    return re.sub(r"\s{2,}", " ", str(text).replace("—", "-").replace("–", "-").replace(";", ",")
                  .replace("*", "").replace("#", ""))


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def bootstrap():
    """Fresh machine (cloud run): build the ticker universe and SEC ticker map from scratch (~10 s)."""
    import edgar
    import universe
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.RAW.mkdir(parents=True, exist_ok=True)
    config.EDGAR.mkdir(parents=True, exist_ok=True)
    path = config.DATA / "universe.parquet"
    if not path.exists() or (pd.Timestamp.now() - pd.Timestamp(path.stat().st_mtime, unit="s")).days >= 7:
        for attempt in range(3):          # the exchange symbol files are sometimes half-published: retry
            universe.download(force=True)
            try:
                universe.build()
                break
            except RuntimeError as e:
                print(f"universe attempt {attempt + 1}: {e}")
                if attempt == 2:
                    raise
                time.sleep(20)
    tc = config.DATA / "ticker_cik.parquet"
    if not tc.exists():
        m = edgar.ticker_map()
        u = pd.read_parquet(path)
        u.merge(m[["ticker", "cik"]], on="ticker", how="left")[["ticker", "cik"]].to_parquet(tc)


def load_universe():
    bootstrap()
    u = pd.read_parquet(config.DATA / "universe.parquet")
    return u[["ticker", "yahoo", "exchange", "nyse_american", "smg_exchange_ok", "is_adr"]]


def build_table(now_ct):
    u = load_universe()
    allq = live.yahoo_quotes()                                  # every stock, live, timestamped
    q = allq.merge(u, on="yahoo", how="inner")                  # common stocks on our exchanges only
    session = q["quote_time_ny"].dt.normalize().mode()[0]
    stale = q["quote_time_ny"].dt.normalize() < session
    if stale.mean() > 0.5:
        raise SystemExit("Yahoo quotes look stale. Try again in a minute.")
    q = q[~stale]
    try:
        scr = live.nasdaq_screener()[["ticker", "name", "industry", "sector", "mcap_nasdaq", "last"]]
        scr = scr.rename(columns={"last": "nasdaq_last"})   # Nasdaq price may be stale, used only to back out shares
        q = q.merge(scr, on="ticker", how="left")
    except Exception:
        q["name"], q["industry"], q["sector"], q["mcap_nasdaq"], q["nasdaq_last"] = q["long_name"], "", "", np.nan, np.nan
    q["name"] = q["name"].fillna(q["long_name"]).fillna(q["ticker"])
    # market cap at TODAY's price: Yahoo shares x price, and Nasdaq's shares (cap / its price) x price
    q["mcap_yahoo"] = q["shares_out"] * q["price"]
    q["mcap_nasdaq"] = q["mcap_nasdaq"] / q["nasdaq_last"] * q["price"]
    q["mcap"] = q[["mcap_yahoo", "mcap_nasdaq"]].max(axis=1)
    q["mcap_low"] = q[["mcap_yahoo", "mcap_nasdaq"]].min(axis=1)    # the $25M floor is checked on this one
    movers = q[q["pct"] >= config.SCAN_PREFILTER_GAIN].copy()
    ctx = pd.concat([live.daily_context(c, session) for c in chunks(list(movers["yahoo"]), 150)], ignore_index=True)
    d = movers.merge(ctx, on="yahoo", how="left")
    # if Yahoo history is missing, fall back to the quote's previous close
    d["prev_close"] = d["prev_close"].fillna(d["prev_close_q"])
    d["session"] = session
    d["last_bar_ny"] = d["quote_time_ny"]
    ind = q.dropna(subset=["pct"]).groupby("industry")["pct"].agg(list).to_dict()

    # industry peers from the whole screener (leave the stock itself out)
    def peer(row):
        xs = list(ind.get(row["industry"], []))
        if row["pct"] in xs:
            xs.remove(row["pct"])
        return (np.median(xs), len(xs)) if len(xs) >= 5 else (np.nan, len(xs))

    pm = d.apply(peer, axis=1, result_type="expand")
    d["peer_ret"], d["peer_n"] = pm[0], pm[1]

    pc, px, hi = d["prev_close"], d["price"], d["high"]
    d["gain"] = px / pc - 1
    run = hi - pc
    d["fade"] = np.where(run > 0, (hi - px) / run, np.nan)
    d["fade_fail_price"] = pc + config.FADE_FAIL_FRACTION * run
    d["gap"] = d["open"] / pc - 1
    d["below_open"] = px < d["open"]
    d["vol_ratio"] = d["volume_today"] / d["vol_avg30"]
    d["prior_run_5d"] = pc / d["close_5d_ago"] - 1
    for n in (20, 50, 200):
        d[f"vs_ma{n}"] = px / d[f"ma{n}"] - 1
    d["listing_days"] = (session - d["first_date"]).dt.days
    d["new_listing"] = d["history_days"] < 250            # less than ~1 year of history in Yahoo
    d["rs_12m"] = (session - d["last_reverse_split"]).dt.days <= 365
    d["sector_move"] = (d["peer_ret"] >= config.SECTOR_MOVE_MIN_PEER_GAIN) & (d["peer_ret"] >= config.SECTOR_MOVE_RATIO * d["gain"])
    d["rule3_risk"] = (d["vol_avg30"] < config.RULE3_MIN_AVG_VOLUME)
    d["extended"] = d["prior_run_5d"] >= config.V2_EXTENDED_RUN
    d["setup_A"] = (d["gain"] >= config.V2_MIN_GAIN) & (d["fade"] >= config.V2_MIN_FADE) & (d["vol_ratio"] >= config.V2_MIN_VOL_RATIO)
    d["setup_B"] = (d["gap"] >= config.V2_MIN_GAP) & d["below_open"] & (d["vol_ratio"] >= config.V2_MIN_VOL_RATIO)
    # V3: only volatile names with big-drop odds
    d["big_move_ok"] = (d["vol20"] >= config.V3_MIN_DAILY_MOVE) & ((d["gain"] >= config.V3_BIG_SPIKE) | (d["vol20"] >= config.V3_VOLATILE))
    d["setup_A"] &= d["big_move_ok"]
    d["setup_B"] &= d["big_move_ok"]
    d["p5"] = [(odds.lookup(g, v) or {}).get("p5", 0.0) for g, v in zip(d["gain"].fillna(0), d["vol20"])]
    d["rank_key"] = np.log(d["vol_ratio"].clip(lower=1)) + d["fade"].clip(0, 1).fillna(0) + d["gain"].clip(0, 1)
    return d, session


def hard_rule_fail(r):
    """First SMG hard rule a stock fails, or '' if it passes."""
    if not r["smg_exchange_ok"]:
        return "NYSE American (SMG eligibility unclear, excluded)" if r["nyse_american"] else "exchange not allowed"
    if pd.isna(r.get("prev_close")) or r.get("history_days", 0) < 1:
        return "first trading day (SMG needs a price the day before)"
    if r["prev_close"] < config.MIN_PRICE:
        return f"previous close ${r['prev_close']:.2f} under $3"
    if r["price"] < config.MIN_PRICE:
        return f"price ${r['price']:.2f} under $3"
    # SMG may check at yesterday's close with its own share count, so use the lower source at the lower price
    mc = r["mcap_low"] * min(1.0, r["prev_close"] / r["price"])
    floor = config.MIN_MARKET_CAP * config.MCAP_SAFETY
    if pd.isna(mc):
        return "market cap unknown (SMG needs $25M+)"
    if mc < floor:
        return f"market cap ${mc / 1e6:.1f}M under ${floor / 1e6:.1f}M ($25M SMG floor + safety margin)"
    return ""


def setup_fail(r):
    if r["setup_A"] or r["setup_B"]:
        return ""
    why = []
    if not r["big_move_ok"]:
        vm = r["vol20"]
        why.append(f"too quiet for a big drop (typical move {vm:.1%}/day, need 3%+, and 5%+ unless the spike is 20%+)"
                   if pd.notna(vm) else "too little history to judge volatility")
    if r["vol_ratio"] < config.V2_MIN_VOL_RATIO:
        why.append(f"volume only {r['vol_ratio']:.1f}x average (need 5x)")
    if r["gain"] >= config.V2_MIN_GAIN and not (r["fade"] >= config.V2_MIN_FADE):
        why.append(f"no fade ({r['fade']:.2f}, need 0.25, holding near the high)")
    if r["gain"] < config.V2_MIN_GAIN and not r["setup_B"]:
        why.append("not a 10% spike or a 15% gap below its open")
    return ", ".join(why) or "setup not met"


def check_catalysts(r, now_ny, earn_today, earn_prev):
    """News + filings + earnings. Returns dict with kill flag and notes."""
    # news cutoff = now, unless we are scanning a session that already ended on an earlier date
    cutoff = now_ny.strftime("%H:%M") if now_ny.normalize() <= r["session"] else "23:59"
    h = news.headlines_for_day(r["ticker"], r["name"], r["session"], cutoff=cutoff)
    try:
        y = news.yahoo_news(r["yahoo"], days=3)
    except Exception:
        y = pd.DataFrame(columns=h.columns)
    allh = pd.concat([h, y], ignore_index=True).drop_duplicates("title")
    s = news.summarize(allh)
    out = {"news_kill": s["news_kill"], "news_cats": s["news_cats"], "news_n": s["news_n"],
           "news_top": s["news_top"], "offering_news": s["news_offering"],
           "recent_headlines": allh.sort_values("time_ny", ascending=False).head(6) if len(allh) else allh}
    # earnings: reported this morning or last night
    t = r["ticker"]
    e_today = earn_today[earn_today["symbol"] == t]
    e_prev = earn_prev[(earn_prev["symbol"] == t) & earn_prev["time"].str.contains("after", na=False)]
    out["earnings"] = len(e_today) > 0 or len(e_prev) > 0
    # SEC filings since 4 PM the previous business day
    fl = live.fresh_filings(r["cik"], r["session"]) if pd.notna(r.get("cik")) else pd.DataFrame()
    start = (r["session"] - pd.tseries.offsets.BDay(1)).replace(hour=16)
    if len(fl):
        recent = fl[fl["accepted_ny"] >= start]
        dil = fl[fl["form"].isin({"S-3", "S-3/A", "F-3", "F-3/A", "S-3ASR", "F-3ASR", "S-1", "S-1/A", "F-1", "F-1/A",
                                  "424B1", "424B2", "424B3", "424B4", "424B5", "424B7"})
                 & (fl["filing_date"] >= r["session"] - pd.Timedelta(days=365))]
        out["filings_recent"] = ", ".join(f"{a} ({b})" if b else a for a, b in zip(recent["form"], recent["items"].fillna("")))
        items = " ".join(recent["items"].fillna(""))
        # 8-K item 2.02 = results, 1.01 = material agreement: these count as real catalysts
        out["filing_kill"] = recent["form"].isin({"10-Q", "10-K", "20-F", "40-F"}).any() or bool(re.search(r"\b(2\.02|1\.01)\b", items))
        out["dilution_on_file"] = ", ".join(sorted(set(dil["form"])))[:80]
    else:
        out.update({"filings_recent": "", "filing_kill": False, "dilution_on_file": ""})
    # market cap from every source (Yahoo quote, Nasdaq, Yahoo info, SEC filings). The LOWEST must clear the floor.
    px = min(r["price"], r["prev_close"])
    srcs = {"yahoo_quote": r["mcap_yahoo"] * px / r["price"], "nasdaq": r["mcap_nasdaq"] * px / r["price"]}
    srcs.update(live.mcap_sources(r["yahoo"], r.get("cik"), px))
    srcs = {k: v for k, v in srcs.items() if pd.notna(v) and v > 0}
    out["mcap_srcs"] = srcs
    out["mcap_min"] = min(srcs.values()) if srcs else np.nan
    floor = config.MIN_MARKET_CAP * config.MCAP_SAFETY
    # GOW: every Yahoo/Nasdaq figure said $189M, SMG said under $25M, and the SEC had no share count. Unconfirmed = out.
    out["mcap_kill"] = not (out["mcap_min"] >= floor) or "sec" not in srcs
    out["kill"] = out["news_kill"] or out["earnings"] or out["filing_kill"] or out["mcap_kill"]
    reasons = []
    if out["mcap_kill"]:
        reasons.append("market cap unknown" if not srcs else
                       f"market cap: lowest source ${out['mcap_min'] / 1e6:.1f}M, need ${floor / 1e6:.1f}M+"
                       if out["mcap_min"] < floor else "market cap not confirmed by SEC filings (SMG's number may be far lower)")
    if out["news_kill"]:
        reasons.append(f"news catalyst [{s['news_cats']}]")
    if out["earnings"]:
        reasons.append("earnings")
    if out["filing_kill"]:
        reasons.append(f"filing catalyst ({out['filings_recent']})")
    out["kill_reason"] = ", ".join(reasons)
    return out


def money(x):
    return f"${x:,.0f}"


def pick_dollars(r):
    """V3 pick size from its backtest bucket (config.SIZE_BY_BUCKET)."""
    return config.SIZE_BY_BUCKET.get(odds.bucket(r["gain"], r["vol20"]), config.POSITION_DOLLARS)


def main():
    now_ct = pd.Timestamp.now(tz="America/Chicago").tz_localize(None)
    now_ny = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    d, session = build_table(now_ct)
    tc = pd.read_parquet(config.DATA / "ticker_cik.parquet")
    d = d.merge(tc, on="ticker", how="left")
    d["session"] = session
    d["hard_fail"] = d.apply(hard_rule_fail, axis=1)
    d["setup_why"] = d.apply(setup_fail, axis=1)

    gainers = d[d["gain"] >= config.V2_MIN_GAIN].sort_values("gain", ascending=False)
    cands = d[(d["hard_fail"] == "") & (d["setup_A"] | d["setup_B"])].sort_values(["p5", "rank_key"], ascending=False)

    nxt = session + pd.tseries.offsets.BDay(1)
    earn_today = live.earnings_on(session)
    earn_prev = live.earnings_on(session - pd.tseries.offsets.BDay(1))
    earn_next = live.earnings_on(nxt)

    checked = {}
    for _, r in cands.iterrows():
        checked[r["ticker"]] = check_catalysts(r, now_ny, earn_today, earn_prev)
    cands = cands.assign(kill=[checked[t]["kill"] for t in cands["ticker"]]) if len(cands) else cands.assign(kill=[])
    picks = cands[~cands["kill"]].head(config.MAX_OPEN_SHORTS) if len(cands) else cands

    # BACKUPS: never leave the list empty. Best remaining eligible gainers, by tier, news-checked.
    backups = d.iloc[0:0]
    need = config.MIN_LIST - len(picks)
    if need > 0:
        pool = d[(d["hard_fail"] == "") & ~d["ticker"].isin(set(cands["ticker"])) & (d["gain"] >= 0.01)].copy()
        pool["tier"] = np.where((pool["fade"] >= config.V2_MIN_FADE) & (pool["vol_ratio"] >= 2), 2,
                                np.where(pool["fade"] >= config.V2_MIN_FADE, 3, 4))
        # within a tier, push the blowup-prone kinds last: fresh listings and stocks already extended
        pool["risky"] = (pool["extended"].fillna(False) | (pool["listing_days"] < 60)).astype(int)
        pool["quiet"] = (~(pool["vol20"] >= config.V3_MIN_DAILY_MOVE)).astype(int)   # you want big movers, quiet names go last
        # biggest gainers first (10%+, then 5%+, 3%+, 1%+), each band ranked by tier
        pool["band"] = np.select([pool["gain"] >= config.V2_MIN_GAIN, pool["gain"] >= 0.05, pool["gain"] >= 0.03], [0, 1, 2], 3)
        pool = pool.sort_values(["band", "quiet", "tier", "risky", "rank_key"], ascending=[True, True, True, True, False])
        # many fail the news / earnings / SEC market cap check (earnings season kills a lot), so keep going down the
        # list until it is full. Oct 30: the old cap of 40 checks left only 1 of 4.
        keep, why_killed = [], {}
        for _, r in pool.head(150).iterrows():
            checked[r["ticker"]] = check_catalysts(r, now_ny, earn_today, earn_prev)
            c = checked[r["ticker"]]
            if not c["kill"]:
                keep.append(r["ticker"])
            else:
                for k in c["kill_reason"].split(", "):
                    k = k.split(" (")[0].split(" [")[0].split(":")[0]
                    why_killed[k] = why_killed.get(k, 0) + 1
            if len(keep) >= need:
                break
        print(f"backup search: kept {len(keep)} of {need} needed, killed {sum(why_killed.values())}: {why_killed}")
        backups = pool[pool["ticker"].isin(keep)]

    # open picks from earlier days: COVER or HOLD
    trades = tracker.load()
    verdicts = tracker.check(trades, session, earn_next)

    L = []
    p = lambda s="": L.append(clean(s))
    after_close = now_ct.hour >= 15
    p(f"SMG SHORT SCAN  {now_ct:%Y-%m-%d %H:%M} Central  (session {session.date()}, "
      f"quotes as of {d['last_bar_ny'].max():%H:%M} New York)")
    p("After the close: these are FINAL numbers." if after_close else
      "Intraday scan: numbers move until 3 PM Central. Recheck the skip level before you place each order.")
    p(f"Stocks up 10%+ on Nasdaq/NYSE: {len(gainers)}.  Passed SMG rules + a V3 setup: {len(cands)}.  "
      f"Killed by news/filings/earnings: {int(cands['kill'].sum()) if len(cands) else 0}.")
    p(BACKTEST_NOTE)
    p("")
    cover_lines = []
    real = tracker.real_check(config.OUTPUT / "smg" / "positions.json", trades, session, earn_next)
    if real:
        # real positions go to the email and the (private) run log only, not the public website
        cover_lines = ["COVER CHECK from your real SMG account"] + real
        print("\n".join(cover_lines))
        cover_lines = [clean(x).strip() for x in cover_lines]
        verdicts = []
        p("COVER CHECK: your real SMG positions are in the email (not published here).")
        p("")
    if verdicts:
        cover_lines.append("COVER CHECK  open picks from earlier scans (ignore any you did not take)")
        for t, v, why, px, pnl in sorted(verdicts, key=lambda x: x[1] != "COVER"):
            now = f"now ${px:.2f}, {pnl:+.1%} for the short" if px else "price n/a"
            cover_lines.append(f"   {v}  {t['ticker']} {t['shares']:,} sh shorted {t['date']} at ${t['entry']:.2f}, {now}. {why}")
        for x in cover_lines:
            p(x)
        p("")
        cover_lines = [clean(x).strip() for x in cover_lines]

    if picks.empty and backups.empty:
        p("SIT OUT. No eligible stock at all today.")
    elif picks.empty:
        p("NO V3 SETUP TODAY. Backups below are the best available.")
    else:
        p(f"PICKS ({len(picks)})  sized by setup strength ($10k / $20k / $30k), max {config.MAX_OPEN_SHORTS} open")
    if len(picks) + len(backups):
        p(f"RANKED 1 to {len(picks) + len(backups)}, best first. Take them in order and stop when SMG buying power runs out "
          f"(max {config.MAX_OPEN_SHORTS} shorts open at once).")
    def pct(x):
        return f"{x:+.0%}" if pd.notna(x) else "n/a"

    def show(i, r, dollars, setup):
        c = checked[r["ticker"]]
        shares = max(config.MIN_SHORT_SHARES, math.floor(dollars / r["price"]))
        val = shares * r["price"]
        p("-" * 100)
        p(f"{i}. {r['ticker']}  {r['name'][:60]}  ({r['exchange']})   setup: {setup}")
        it = live.intraday_today([r["yahoo"]])
        ht = f" at {it['high_time_ny'].iloc[0]:%H:%M} NY" if len(it) else ""
        p(f"   Price ${r['price']:.2f}  today {r['gain']:+.1%}  open ${r['open']:.2f} (gap {r['gap']:+.1%})  "
          f"high ${r['high']:.2f}{ht}  low ${r['low']:.2f}  prev close ${r['prev_close']:.2f}")
        p(f"   Fade {r['fade']:.2f}  (fade-fail price ${r['fade_fail_price']:.2f})   volume {r['vol_ratio']:.1f}x 30-day avg "
          f"({r['volume_today']:,.0f} vs {r['vol_avg30']:,.0f})   typical daily move "
          + (f"{r['vol20']:.1%}" if pd.notna(r['vol20']) else "n/a"))
        o = odds.lookup(r["gain"], r["vol20"]) if (r["setup_A"] or r["setup_B"]) else None
        if o:
            p(f"   BIG-DROP ODDS (backtest, {o['n']} similar trades): fell 5%+ next day {o['p5']:.0%}, fell 10%+ {o['p10']:.0%}, "
              f"rose 10%+ against you {o['up10']:.0%}, average short {o['avg']:+.1%}")
        else:
            p("   BIG-DROP ODDS: no backtest bucket (not a V3 setup). Expect weaker, coin-flip odds.")
        fl_, so, si = live.float_shares(r["yahoo"])
        mc_y, mc_n = r["mcap_yahoo"], r["mcap_nasdaq"]
        conflict = pd.notna(mc_y) and pd.notna(mc_n) and not (1 / 3 <= mc_y / mc_n <= 3)
        p(f"   Market cap ${c['mcap_min'] / 1e6:,.0f}M (lowest of: "
          + ", ".join(f"{k} ${v / 1e6:,.0f}M" for k, v in c["mcap_srcs"].items()) + ")"
          + (f"  CONFLICT: Yahoo ${mc_y / 1e6:,.0f}M vs Nasdaq ${mc_n / 1e6:,.0f}M, check split history" if conflict else "")
          + (f"   float {fl_ / 1e6:,.1f}M shares" if fl_ else "") + (f"   short interest {si:.0%} of float" if si else ""))
        age = "over 1 year" if not r["new_listing"] else f"{int(r['listing_days'])} days"
        p(f"   Listing age {age}   RSI(prev close) {r['rsi_prev']:.0f}   vs 20/50/200-day avg "
          f"{pct(r['vs_ma20'])} / {pct(r['vs_ma50'])} / {pct(r['vs_ma200'])}   prior 5-day run {pct(r['prior_run_5d'])}")
        p(f"   Sector check: {r['industry']} peers median {r['peer_ret']:+.1%} ({int(r['peer_n'])} stocks)"
          + ("  SECTOR MOVE" if r["sector_move"] else "  stock moving alone"))
        flags = []
        if r["rule3_risk"]:
            flags.append(f"RULE 3 RISK: 30-day avg volume {r['vol_avg30']:,.0f} under 100,000")
        if r["extended"]:
            flags.append("EXTENDED: ran 30%+ in the 5 days before today (past blowups came from these)")
        if r["rs_12m"]:
            flags.append(f"reverse split {r['last_reverse_split']:%Y-%m-%d}")
        if c["dilution_on_file"]:
            flags.append(f"dilution tools on file: {c['dilution_on_file']}")
        if c["offering_news"]:
            flags.append("offering/placement in the news (dilution, usually helps a short)")
        if (earn_next["symbol"] == r["ticker"]).any():
            flags.append("EARNINGS TOMORROW: skip or accept event risk")
        spread = max(c["mcap_srcs"].values()) / c["mcap_min"] if c["mcap_srcs"] else 1
        if spread > 2:
            flags.append(f"MARKET CAP SOURCES DISAGREE {spread:.0f}x: confirm SMG shows $25M+ before ordering")
        if r["price"] < 3.5:
            flags.append("near the $3 floor: if it closes under $3, SMG may block the order")
        p("   Flags: " + (" | ".join(flags) if flags else "none"))
        p(f"   News: {c['news_n']} relevant headlines, categories [{c['news_cats'] or 'none'}]. "
          f"Filings since yesterday 4 PM: {c['filings_recent'] or 'none'}")
        for h in c["recent_headlines"].itertuples():
            p(f"      {h.time_ny:%m-%d %H:%M} [{h.category}] {h.title[:110]}")
        p(f"   PLAN: short {shares:,} shares between 2:00 and 2:55 PM Central, fills at today's close (about ${r['price']:.2f}). "
          f"Position {money(val)} = {val / config.ACCOUNT_SIZE:.1%} of $100k.")
        if r["fade"] >= config.V2_MIN_FADE:
            p(f"   SKIP if, when you place it, price is above ${r['fade_fail_price']:.2f} (fade gone) "
              f"or above today's high ${r['high']:.2f}, or new news hits.")
        else:
            p(f"   SKIP if, when you place it, price is above today's high ${r['high']:.2f} (still running), or new news hits.")
        hold = config.HOLD_DAYS_V3 if (r["setup_A"] or r["setup_B"]) else config.HOLD_DAYS_BACKUP
        p(f"   HOLD {hold} trading day{'s' if hold > 1 else ''}: cover on {tracker.cover_date(session, hold)} between 2:00 and 2:55 PM Central"
          + (" (5-day hold: avg +9%, median +14%, 72% winners in the daily backtest). Cover early if it runs 40%+ against you."
             if hold > 1 else " (backup: no edge in a longer hold)."))
        p(f"   Reference levels: gap fill ${r['prev_close']:.2f} ({(r['prev_close'] / r['price'] - 1):+.1%}),"
          f" 10-day support ${r['support_10d']:.2f}. SMG cannot fill at these intraday, they are for judging the trade only.")
        p(f"   Next-day outcomes on {money(val)}: stock -5% = +{money(val * 0.05 - 10)}, -15% = +{money(val * 0.15 - 10)}, "
          f"+10% = -{money(val * 0.10 + 10)}, +30% = -{money(val * 0.30 + 10)}, +100% gap squeeze = -{money(val + 10)}.")

    for i, (_, r) in enumerate(picks.iterrows(), 1):
        show(i, r, pick_dollars(r),
             " + ".join([s for s, k in (("A spike-fade-volume", "setup_A"), ("B gap-fade-volume", "setup_B")) if r[k]]))
    if len(backups):
        p("")
        p(f"BACKUP PICKS ({len(backups)})  lower conviction, small size ($2,500). No V3 setup or not enough of them today.")
        p("   Backtest of backups on days without a V2 pick: about break-even on average, median +1%, 61% winners. "
          "Take them only if you want a position, at the size shown.")
        tier_name = {2: "backup tier 2: fade + volume 2x+", 3: "backup tier 3: fade, light volume",
                     4: "backup tier 4: best of the rest (no fade signal, weakest)"}
        for j, (_, r) in enumerate(backups.iterrows(), len(picks) + 1):
            show(j, r, config.BACKUP_DOLLARS[int(r["tier"])], tier_name[int(r["tier"])])

    # stacking / macro
    p("")
    if len(picks) >= 2:
        dup = picks["industry"].value_counts()
        dup = dup[dup > 1]
        if len(dup):
            p(f"WARNING: {', '.join(dup.index)} has more than one pick. They can move on the same headline. Keep only the best one.")
    ev = live.economic_events(nxt)
    major = ev[ev["major"]] if len(ev) else ev
    p(f"MACRO {nxt.date()}: " + ("; ".join(f"{e.gmt} GMT {e.eventName}" for e in major.itertuples()).replace(";", ",")
                                if len(major) else "no major US releases listed"))
    if len(major) and len(picks) >= 2:
        p("   All picks are shorts, so a hot or cold release moves them together. With many picks open, one bad macro day hits all of them at once.")

    # excluded gainers
    p("")
    p("EXCLUDED GAINERS (up 10%+)")
    for _, r in gainers.iterrows():
        if r["ticker"] in set(picks["ticker"]) | set(backups["ticker"]):
            continue
        reason = r["hard_fail"] or r["setup_why"]
        if not reason and r["ticker"] in checked:
            reason = "killed: " + checked[r["ticker"]]["kill_reason"]
        if not reason and r["ticker"] in set(cands["ticker"]):
            reason = f"ranked below the top {config.MAX_OPEN_SHORTS}"
        p(f"   {r['ticker']:6s} {r['gain']:+7.1%}  ${r['price']:>8.2f}  {reason}")

    # checklist
    p("")
    p("CHECKLIST")
    p("   8:00 AM  Check premarket for open shorts. If big news hit overnight, plan to cover at 2 PM.")
    p("   Lunch    Nothing to do in SMG (orders fill at the close anyway). Read news on open shorts.")
    p("   2:00-2:30 PM  Run this scanner. Place COVERS for shorts entered yesterday. Place new shorts from PICKS.")
    p("   Before each order  Price still under the skip level, no fresh news.")

    tracker.add(trades, [(r, pick_dollars(r), "V3", config.HOLD_DAYS_V3) for _, r in picks.iterrows()]
                + [(r, config.BACKUP_DOLLARS[int(r["tier"])], "backup", config.HOLD_DAYS_BACKUP) for _, r in backups.iterrows()],
                session)
    tracker.save(trades)

    text = "\n".join(L)
    # short version for email / phone: header, picks, macro, top 10 excluded
    short = [L[0], L[2] if len(L) > 2 else ""]
    short += cover_lines
    if picks.empty:
        short.append("No V3 setup today." if len(backups) else "SIT OUT. No eligible stock today.")
    rows_ = [(r, pick_dollars(r), "SHORT") for _, r in picks.iterrows()] + \
            [(r, config.BACKUP_DOLLARS[int(r["tier"])], "BACKUP SHORT (lower conviction)") for _, r in backups.iterrows()]
    for n, (r, dollars, label) in enumerate(rows_, 1):
        sh = max(config.MIN_SHORT_SHARES, math.floor(dollars / r["price"]))
        o = odds.lookup(r["gain"], r["vol20"]) if (r["setup_A"] or r["setup_B"]) else None
        oz = f"Odds: 5%+ drop {o['p5']:.0%}, 10%+ drop {o['p10']:.0%}. " if o else ""
        short.append(clean(f"{n}. {label} {r['ticker']} {sh:,} shares (~${sh * r['price']:,.0f}) at the close. Now ${r['price']:.2f} "
                           f"({r['gain']:+.1%}), fade {r['fade']:.2f}, volume {r['vol_ratio']:.0f}x. {oz}"
                           + (f"SKIP if above ${r['fade_fail_price']:.2f} when you place it. " if r["fade"] >= config.V2_MIN_FADE
                              else f"SKIP if above today's high ${r['high']:.2f}. ")
                           + (f"Hold {config.HOLD_DAYS_V3} days, cover {tracker.cover_date(session, config.HOLD_DAYS_V3)} 2-3 PM."
                              if label == "SHORT" else "Cover tomorrow 2-3 PM.")))
    short += [x for x in L if x.startswith("MACRO")]
    short.append("Top excluded: " + ", ".join(
        f"{r['ticker']} {r['gain']:+.0%} ({(r['hard_fail'] or r['setup_why'] or 'killed')[:40]})"
        for _, r in gainers[~gainers["ticker"].isin(set(picks["ticker"]) | set(backups["ticker"]))].head(8).iterrows()))
    out_dir = config.OUTPUT / "scans"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{now_ct:%Y-%m-%d_%H%M}"
    (out_dir / f"scan_{stamp}.txt").write_text(text)
    (out_dir / "latest.txt").write_text(text)
    (out_dir / "latest_short.txt").write_text("\n".join(short))
    keep = ["ticker", "name", "exchange", "price", "gain", "open", "gap", "high", "low", "prev_close", "fade",
            "fade_fail_price", "vol_ratio", "mcap", "industry", "peer_ret", "setup_A", "setup_B",
            "rank_key", "hard_fail", "setup_why", "rule3_risk", "extended", "rs_12m"]
    gainers[keep].to_csv(out_dir / f"scan_{stamp}.csv", index=False)
    print(text)
    print(f"\nSaved {out_dir / f'scan_{stamp}.txt'}")


if __name__ == "__main__":
    main()
