# Stock Market Game short scanner and backtester

I wrote this for The Stock Market Game (SMG), a school competition where each team trades a simulated $100,000 account. The idea I wanted to test: stocks that jump 10% or more in a day with no news behind them tend to give some of it back, so shorting them near the close should make money on average.

The project has two parts. A backtester checks that idea against a year of real market data, and a daily scanner finds today's candidates and emails them before the 3 PM Central cutoff for SMG orders.

All of this is fake money. Nothing here is investment advice.

## How the scanner works

Every weekday at about 2:15 PM Central it:

1. Pulls the day's top gainers on Nasdaq and NYSE.
2. Drops anything SMG won't allow: price under $3, market cap under $25 million (the lowest estimate from Yahoo, Nasdaq and SEC share counts has to clear $37.5 million, since SMG once rejected a stock that Yahoo overstated), NYSE American or OTC listings, and first-day IPOs.
3. Keeps only stocks that spiked and are already fading. It needs the stock up 10%+, at least 25% of the gain given back from the day's high, volume at 5x its 30-day average or more, and a typical daily move of 3% or more.
4. Throws out anything with a real reason to be up: earnings, a buyout, FDA news, an analyst upgrade, a big contract, an index addition, financing. It checks Google News headlines and fresh SEC filings (8-K, 10-Q, 10-K).
5. Ranks what's left by how often similar spikes fell 5% or more the next day, and writes a web page and an email with share counts and cover dates.

It ran on GitHub Actions, so it worked without my laptop on.

## How the backtest works

- Period: October 2025 to October 2026. Everything after June 15, 2026 was held out and only used once the rules were set, as an out-of-sample check.
- Data: daily and hourly prices from Yahoo Finance, filings and share counts from SEC EDGAR, and headlines from Google News.
- Timing matches how SMG fills orders. Signals are read from a 2:30 PM Central price snapshot rather than the day's final numbers, so the test can't peek at the close. The short is entered at the close and covered at the next day's close. Percent returns below are before commissions. Dollar results subtract SMG's $10 round-trip commission.
- Baselines: every eligible gainer with no filter, and random eligible stocks. Each filter was compared against both.

## Results

Backtest of the final rule set:

| | Trades | Avg return per trade | Median |
|---|---|---|---|
| All (Oct 2025 to Oct 2026) | 332 | +5.3% | +4.7% |
| In-sample | | +4.4% | |
| Out-of-sample (after Jun 15, 2026) | | +7.6% | |

49% of these trades fell 5% or more the next day, and 15% went the wrong way by 10% or more. A second test on daily bars only (no 2:30 PM snapshot) was less favorable for one-day holds: average +1.0%, median +4.9%. It did better on 5-day holds: average +9.1%, median +13.8%, 72% winners.

Some things I tested didn't help and were dropped. A point-scoring system, RSI, dilution filings and sector filters added nothing beyond the basic rules. Shorting a stock's first red day after a run lost money. So did shorting new listings. Long setups (breakouts, bounces) showed no edge.

Live, in the fall 2026 game (Sep 8 to Dec 4): through October 18, my 33 closed shorts were up $22,587, with 70% of them profitable. After that it went badly. The account finished around $86,400, down from $100,000. Most of the damage came from trades that broke my own rules: positions much bigger than planned that I held past their cover date or stop, and a $24,000 loss on a bet ahead of an FDA decision, which is exactly the kind of news event the scanner is built to avoid. The lesson I took is that a tested rule only helps if you size and exit the way you tested it.

## Limits

- One year of data, during a stretch when spike reversals worked unusually well. It may not hold in a different market.
- About 1 to 2% of stocks that were delisted during the period are missing from the data, which flatters the results a little.
- Market cap estimates can disagree badly after reverse splits. The scanner uses the lowest of several sources to stay safe.
- The news check is a keyword classifier, so it misses some headlines and flags some harmless ones.

## Running it

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your-email@example.com"   # the SEC requires a contact

.venv/bin/python run_stage1.py      # download prices, SEC data and build features (slow the first time)
.venv/bin/python run_backtest.py    # backtest report
.venv/bin/python run_scan.py        # today's scan, run between 2:00 and 2:45 PM Central
```

`notify.py` sends the email and reads `GMAIL_USER`, `GMAIL_APP_PASSWORD` and `EMAIL_TO` from environment variables. No credentials are stored in this repo.

## Files

- `config.py`: every threshold and setting in one place
- `run_stage1.py`, `src/universe.py`, `src/prices.py`, `src/edgar.py`, `src/marketcap.py`, `src/features.py`, `src/intraday.py`, `src/survivorship.py`: build the dataset
- `run_backtest.py`, `src/backtest.py`, `research.py`, `backtest_long.py`: backtests and filter research
- `run_scan.py`, `src/live.py`, `src/news.py`, `src/odds.py`, `src/tracker.py`: the daily scanner
- `build_site.py`, `notify.py`: results page and email
- `journal.py`, `check_track_record.py`: trade journal and checks against past trades
