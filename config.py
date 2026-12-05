"""
All settings for the SMG short scanner and backtester live here.
Change a number here and every script picks it up. Nothing else should
hard-code these values.
"""
import os
from pathlib import Path

# ---------- folders ----------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded source files (ticker lists, EDGAR json)
PRICES = DATA / "prices"      # daily price parquet files
EDGAR = DATA / "edgar"        # cached SEC responses
OUTPUT = ROOT / "output"      # scanner reports, backtest reports

# ---------- data pull ----------
HISTORY_START = "2024-12-01"  # extra ~10 months of lead-in so 200-day averages exist
BACKTEST_START = "2025-10-01" # the backtest itself covers about 12.5 months
OUT_OF_SAMPLE_START = "2026-06-15"  # last ~4 months are held back for honest testing
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "")  # SEC requires "Name contact-email". Set it as an environment variable.
SEC_MAX_PER_SEC = 8           # SEC limit is 10 requests per second. Stay under it.

# ---------- SMG hard rules ----------
MIN_PRICE = 3.00              # checked on the signal day AND the entry day
MIN_MARKET_CAP = 25_000_000
MCAP_SAFETY = 1.5             # SMG rejected GOW (Yahoo/Nasdaq said $193M, real ~$13M): the LOWEST of all sources must be 1.5x the floor
ALLOWED_EXCHANGES = {"NASDAQ", "NYSE"}
ALLOW_NYSE_AMERICAN = False   # unclear in SMG rules, so excluded by default
MIN_SHORT_SHARES = 10
COMMISSION_PER_TRADE = 5.00   # $10 round trip
ACCOUNT_SIZE = 100_000

# Rule 3 risk flags ("extremely volatile or infrequently traded")
RULE3_MIN_AVG_VOLUME = 100_000      # 30-day average shares
RULE3_MAX_DAY_RANGE = 0.50          # (high - low) / previous close above this = flag

# ---------- screen settings ----------
TOP_GAINERS_PER_DAY = 20      # how many top gainers to look at each day
MIN_GAIN_PCT = 0.10           # a "spike" means up at least 10% on the day
FADE_RATIO_MIN = 0.25         # (high - close) / (high - prev close)
FADE_FAIL_FRACTION = 0.75     # fade-fail price = prev close + 75% of (high - prev close)
WICK_TO_BODY_MIN = 1.5        # upper wick at least 1.5x the candle body
RSI_HOT = 75
ABOVE_MA20_HOT = 0.30         # price more than 30% above the 20-day average
SECTOR_MOVE_RATIO = 0.5       # peers' median gain >= 50% of the stock's gain = sector move
SECTOR_MOVE_MIN_PEER_GAIN = 0.03  # ...and peers up at least 3%
NEW_LISTING_DAYS = 60
SCORE_THRESHOLD = 4

# ---------- parabolic runners ----------
PARABOLIC_WEEK_GAIN = 1.00    # up 100%+ over 5 trading days
PARABOLIC_CHECKS_NEEDED = 4   # of 6
PARABOLIC_CLOSE_BELOW_HIGH = 0.40
PARABOLIC_VOLUME_MULT = 10
PARABOLIC_DOLLARS = 250       # shares = $250 / entry
PARABOLIC_COVER_MULT = 1.5    # cover on a close above 1.5x entry

# ---------- sizing for standard shorts ----------
RISK_PER_TRADE = 350          # dollars lost if the manual cover price is hit
MAX_POSITION_PCT = 0.20       # catch-up mode (Oct 2026, ~1 month left, ~$25k behind top 30)
MAX_OPEN_SHORTS = 4            # 2026-10-22: one market rally hits every short at once, so keep 3-4 open

# ---------- STRATEGY V2 (adopted 2026-10-19 from the realistic backtest) ----------
# Signals are read at ~2:30 PM Central. Orders fill at the 3 PM Central close.
# Cover order the next day between 2 and 3 PM Central, fills at that close.
# Setup A "spike-fade-volume": up >= 10% now, fade >= 0.25, volume so far >= 5x 30-day avg
# Setup B "gap-fade-volume":   opened >= 15% above prev close, now below the open, volume >= 5x
V2_MIN_GAIN = 0.10
V2_MIN_FADE = 0.25
V2_MIN_VOL_RATIO = 5.0
V2_MIN_GAP = 0.15
V2_EXTENDED_RUN = 0.30        # prior 5-day run >= 30% -> flag (blowup risk), not a filter
POSITION_DOLLARS = 20_000     # default V3 size. No stops exist in SMG, so size IS the risk control.
# Size by backtest bucket (odds.py): put the money where the average short was biggest.
#   50%+ spike (any) or 30-50% spike on a 5%+ mover: avg +7.6% to +12.8%  -> $30k
#   10-20% spike on a 5%+ mover: avg +4.9%                                  -> $20k
#   20-30% spike, or 30-50% on a 3-5% mover: avg +1.7% to +2.8%            -> $10k
SIZE_BY_BUCKET = {("50%+", "normal 3-5%"): 30_000, ("50%+", "volatile 5%+"): 30_000,
                  ("30-50%", "volatile 5%+"): 30_000, ("<20%", "volatile 5%+"): 20_000,
                  ("20-30%", "normal 3-5%"): 10_000, ("20-30%", "volatile 5%+"): 10_000,
                  ("30-50%", "normal 3-5%"): 10_000}
SCAN_PREFILTER_GAIN = 0.01    # stocks up 1%+ get daily context (wide pool so the backup list always fills)
MACRO_KEYWORDS = ["CPI", "Consumer Price", "PPI", "Producer Price", "Nonfarm", "Payroll", "Unemployment Rate",
                  "FOMC", "Fed Interest Rate", "Fed Chair", "GDP", "Retail Sales", "PCE", "Jobless Claims",
                  "ISM", "JOLTS", "Michigan"]

# ---------- BACKUP PICKS (added 2026-10-19: the screener should never be empty) ----------
# When fewer than MIN_LIST picks pass V2, the best remaining eligible gainers are listed as BACKUPS at smaller size.
# Backtest of the fallback on the 47 days with no V2 pick: tier 2 avg -0.02% / median +1.1% / 61% winners (69 trades),
# tier 3 avg +3.7% (only 11 trades). Treat backups as close to a coin flip with a slight edge.
# Holding period (Oct 30 daily-bar backtest of the V3 short, 640 trades: 1-day avg +1.0% / median +4.9%,
# 3-day +5.8% / +9.9%, 5-day +9.1% / +13.8%, 72% winners). Backups have no edge at any hold: keep them to 1 day.
HOLD_DAYS_V3 = 5
HOLD_DAYS_BACKUP = 1
STOP_AGAINST = 0.40           # cover early if a short is up 40% against you
MIN_LIST = 4                  # always list 4 stocks every day (picks first, then backups). Never an empty list.
BACKUP_DOLLARS = {2: 2_500, 3: 2_500, 4: 2_500}   # backups backtest at ~0% avg: small size only   # tier 2: fade + vol >= 2x, tier 3: fade any vol, tier 4: best of the rest

# ---------- STRATEGY V3 FILTER (2026-10-19): target BIG drops (5%+), not small edges ----------
# Keep a V2 signal only if the stock is volatile and the setup has big-drop odds:
#   typical daily move (avg absolute daily return, last 20 days) >= 3%, AND (spike >= 20% OR typical move >= 5%).
# Dropped bucket (spike < 20% on a 3-5% mover): only 30% fell 5%+, 9% fell 10%+.
V3_MIN_DAILY_MOVE = 0.03
V3_VOLATILE = 0.05
V3_BIG_SPIKE = 0.20
