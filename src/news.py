"""
News check for every candidate. Three free sources, no API keys:

1. Google News RSS search. Works for PAST dates too (after:/before: in the query),
   so the backtest can use real headlines instead of only filing proxies.
2. Yahoo Finance headlines via yfinance (live only, last ~10 stories, rate-limited).
3. SEC EDGAR filings (8-K, 6-K, S-1, S-3, F-3, 424B...) from the submissions files.

Headlines are sorted into categories with simple keyword rules. Categories that
match your "valid reason" list KILL a candidate. Mover recaps ("Why is X stock
up today?") and law-firm spam explain nothing, so they are ignored.

Limits you should know:
- Keyword rules miss things and misfire. Always read the flagged headlines yourself.
- Google News coverage of tiny foreign stocks is thin. "No headlines found" is
  weaker evidence than "headlines found and none were catalysts".
- Google may rate-limit heavy use. Every query is cached on disk.
"""
import hashlib
import json
import re
import sys
import time
import urllib.parse as up
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

CACHE = config.DATA / "news_cache"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
_last = [0.0]

# ---------- headline categories ----------
# Order matters: the first matching rule wins. Ignore-type rules go first.
RULES = [
    ("ignore_legal", r"class action|investor (alert|counsel|rights)|rosen law|pomerantz|lead plaintiff|securities fraud|deadline alert|shareholder alert"),
    # consensus/average-target articles are summaries, not a new analyst action
    ("ignore_consensus", r"consensus (rating|price target|target|recommendation)|average (price )?target|stock grades"),
    # analyst actions go BEFORE the recap rule so "X issues positive forecast for Y" is not treated as noise
    ("analyst", r"upgrade|downgrade|initiat(es|ed|ion)|price target|\bpt\b|overweight|outperform|buy rating|reiterat|"
                r"(issues|positive|raises|boosts|lifts|hikes) .{0,40}(forecast|outlook|target|estimate)|"
                r"\b(needham|jefferies|goldman|morgan stanley|jpmorgan|j\.p\. morgan|wainwright|b\. riley|benchmark|maxim|"
                r"roth|lake street|cantor|piper|oppenheimer|baird|btig|ladenburg|canaccord|stifel|truist|wedbush|mizuho|"
                r"barclays|citigroup|citi|ubs|bofa|wells fargo|evercore|raymond james|keybanc|leerink|guggenheim|rbc|cowen|"
                r"craig-hallum|alliance global|d\.a\. davidson|northland|chardan|ascendiant|ef hutton|aegis)\b"),
    ("ignore_recap", r"\bwhy (is|did|are)\b|\bwhy .{0,50}(stock|shares) (is|are) |stocks? (moving|movers|to watch)|movers|top (gainers|losers)|after[- ]hours session|premarket movers|mid-day|midday|what's going on|\bsurg(es|ing) \d+%|\bsoar(s|ing) \d+%|shares are trading (higher|lower)|stock (is )?(up|down) \d|options chain|technical analysis|liquidity mapping|grinds higher|holds gains|price prediction"),
    ("offering", r"public offering|registered direct|private placement|at[- ]the[- ]market|\batm\b|equity line|purchase agreement|resale|prospectus|pric(es|ing|ed) (of )?(its |an |a )?(underwritten|offering|\$)|warrant inducement|shelf registration|form s-3|form f-3|form s-1|form f-1|424b"),
    ("deal", r"acqui(re|res|red|sition)|merger|merge with|takeover|buyout|to be acquired|tender offer|go(ing)? private|definitive agreement|strategic alternatives|letter of intent|\bloi\b|non-binding"),
    ("fda_trial", r"\bfda\b|phase (1|2|3|i|ii|iii)|pivotal|topline|clinical|trial|pdufa|approval|clearance|breakthrough therapy|orphan drug|fast track|\bind\b|\bnda\b|\bbla\b|ema\b|data (readout|presentation)"),
    ("earnings", r"earnings|quarterly results|q[1-4] (results|revenue|sales)|fiscal (year|quarter)|revenue (rose|grew|up|beat)|beats? (estimates|expectations)|guidance|raises (outlook|forecast)|record (revenue|sales)|preliminary results|sales beat"),
    ("contract", r"contract|award(ed)?|purchase order|partnership|partners with|collaborat|agreement with|supply agreement|license|licensing|deploy|selected by|wins?\b"),
    ("index", r"s&p (500|400|600|smallcap|midcap)|russell (2000|3000|1000)|index inclusion|added to the|joins the (nasdaq|s&p|russell)"),
    ("government", r"government|department of|pentagon|\bdod\b|grant|funding from|federal|tariff|executive order|white house|congress"),
    ("financing", r"credit facility|loan|debt financing|investment from|strategic investment|raises \$|secures \$|funding round|convertible note"),
    ("crypto", r"bitcoin|crypto|ethereum|token|treasury strategy|digital asset"),
    ("listing", r"\bipo\b|initial public offering|direct listing|begins trading|debut|spac|business combination"),
    ("split", r"reverse (stock )?split|stock split"),
    ("compliance", r"nasdaq (notice|deficiency|minimum bid)|delist|regain(s|ed)? compliance|hearing panel"),
]
# Categories that count as a "valid reason" and kill a short candidate (from your rules)
KILL = {"deal", "fda_trial", "earnings", "analyst", "contract", "index", "government", "financing"}


def classify(title):
    t = title.lower()
    for name, pat in RULES:
        if re.search(pat, t):
            return name
    return "other"


# ---------- company name cleanup for search ----------
STRIP = re.compile(
    r"\s*[-,]?\s*(class [a-c] )?(common stock|ordinary shares?|american depositary shares?.*|common shares?|"
    r"shares of beneficial interest|units?)\b.*$", re.IGNORECASE)
SUFFIX = re.compile(r"[,.]?\s+(inc|corp|corporation|co|ltd|limited|plc|holdings?|group|n\.?v|s\.?a|ag|lp|llc|company)\.?$", re.IGNORECASE)


def search_name(name):
    n = STRIP.sub("", str(name)).strip(" ,.-")
    for _ in range(3):
        n = SUFFIX.sub("", n).strip(" ,.-")
    return n


# ---------- Google News ----------
def _get(url):
    wait = 1.2 - (time.time() - _last[0])        # about one request per second
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
        except requests.RequestException:
            time.sleep(5)
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 503):
            time.sleep(30 * (attempt + 1))       # backed off by Google: slow down a lot
            continue
        return r
    return None


def google_news(query):
    """Raw Google News RSS search, cached. Returns a list of dicts."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(query.encode()).hexdigest()
    path = CACHE / f"g_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = "https://news.google.com/rss/search?q=" + up.quote(query) + "&hl=en-US&gl=US&ceid=US:en"
    r = _get(url)
    if r is None or r.status_code != 200:
        return []           # not cached, so it will retry next run
    items = []
    for it in ET.fromstring(r.content).findall(".//item"):
        try:
            ts = parsedate_to_datetime(it.findtext("pubDate"))
        except (TypeError, ValueError):
            continue
        items.append({"time_utc": ts.isoformat(), "title": it.findtext("title") or "",
                      "source": (it.find("source").text if it.find("source") is not None else "")})
    path.write_text(json.dumps({"query": query, "items": items}))
    return {"query": query, "items": items}


_DICT = None


def _common_word(w):
    """True if w is an ordinary English word (macOS word list), e.g. 'intelligent', 'disc'."""
    global _DICT
    if _DICT is None:
        try:
            _DICT = {x.strip().lower() for x in open("/usr/share/dict/words")}
        except OSError:
            _DICT = set()
    return w.lower() in _DICT


BUSINESS_CONTEXT = re.compile(r"\b(stock|shares|nasdaq|nyse|inc|ltd|limited|corp|holdings|plc|ceo|announces|reports|initiates|upgrades?|downgrades?|overweight|outperform|rating|price target|fda|phase)\b", re.I)


def is_relevant(title, ticker, q_name):
    """
    Keep a headline only if it is clearly about this company.
    - Ticker in stock form always counts: (IRON), NASDAQ: IRON, $IRON, "IRON stock".
    - Company name of 2+ words (e.g. "Disc Medicine") counts when it appears.
    - One-word names count only if the word is not ordinary English ("Savara" yes,
      "Intelligent" no) or the headline also has business words like "stock" or "Inc".
    - Names under 4 letters (e.g. "PTL") must appear in stock form, like a ticker.
    """
    tk = re.escape(ticker.upper())
    if re.search(rf"\({tk}[).]|(nasdaq|nyse|nysearca|amex)[a-z]*:\s*{tk}\b|\${tk}\b|\b{tk} (stock|shares)",
                 title, re.IGNORECASE):
        return True
    n = q_name.lower().strip()
    if len(n) < 4 or not re.search(rf"\b{re.escape(n)}\b", title.lower()):
        return False
    if len(n.split()) >= 2:
        return True
    return (not _common_word(n)) or bool(BUSINESS_CONTEXT.search(title))


def headlines_for_day(ticker, name, day, lookback_days=1, cutoff="15:30"):
    """
    Headlines you could have seen by order time on `day`.
    Window: from 4 PM New York time `lookback_days` trading days before, through
    `cutoff` New York time on `day` (15:30 NY = 2:30 PM Central, when you place orders).
    """
    day = pd.Timestamp(day)
    start = (day - pd.tseries.offsets.BDay(lookback_days)).replace(hour=16)
    hh, mm = (int(x) for x in cutoff.split(":"))
    end = day.replace(hour=hh, minute=mm)
    q_name = search_name(name)
    query = f'("{q_name}" OR "{ticker} stock") after:{(start - pd.Timedelta(days=1)).date()} before:{(day + pd.Timedelta(days=1)).date()}'
    res = google_news(query)
    items = res["items"] if isinstance(res, dict) else res
    rows = []
    for it in items:
        t = pd.Timestamp(it["time_utc"]).tz_convert("America/New_York").tz_localize(None)
        if start <= t <= end and is_relevant(it["title"], ticker, q_name):
            rows.append({"time_ny": t, "title": it["title"], "source": it["source"],
                         "category": classify(it["title"])})
    return pd.DataFrame(rows, columns=["time_ny", "title", "source", "category"])


def summarize(h):
    """One-line verdict from a headline table."""
    if h.empty:
        return {"news_n": 0, "news_kill": False, "news_offering": False, "news_cats": "", "news_top": ""}
    real = h[~h["category"].str.startswith("ignore")]
    cats = sorted(set(real["category"]))
    kill_rows = real[real["category"].isin(KILL)]
    top = (kill_rows if len(kill_rows) else real).head(3)
    return {
        "news_n": len(real),
        "news_kill": len(kill_rows) > 0,
        "news_offering": (real["category"] == "offering").any(),
        "news_cats": ",".join(cats),
        "news_top": " || ".join(f"[{c}] {t[:120]}" for c, t in zip(top["category"], top["title"])),
    }


# ---------- Yahoo (live only) ----------
def yahoo_news(ticker, days=3):
    import yfinance as yf
    try:
        items = yf.Ticker(ticker).news or []
    except Exception:
        return pd.DataFrame(columns=["time_ny", "title", "source", "category"])
    rows = []
    cutoff = pd.Timestamp.now(tz="America/New_York").tz_localize(None) - pd.Timedelta(days=days)
    for n in items:
        c = n.get("content", n)
        ts = c.get("pubDate") or c.get("providerPublishTime")
        if ts is None:
            continue
        t = (pd.Timestamp(ts, unit="s", tz="UTC") if isinstance(ts, (int, float)) else pd.Timestamp(ts))
        t = t.tz_convert("America/New_York").tz_localize(None)
        if t >= cutoff:
            title = c.get("title") or ""
            rows.append({"time_ny": t, "title": title, "source": (c.get("provider") or {}).get("displayName", "Yahoo"),
                         "category": classify(title)})
    return pd.DataFrame(rows, columns=["time_ny", "title", "source", "category"])


if __name__ == "__main__":
    # quick self-test on known cases
    for t, n, d in [("SVRA", "Savara, Inc. - Common Stock", "2026-10-07"),
                    ("LEGN", "Legend Biotech Corporation - American Depositary Shares", "2026-10-14"),
                    ("AEHL", "Antelope Enterprise Holdings Limited - Class A Ordinary Shares", "2026-10-14"),
                    ("IRON", "Disc Medicine, Inc. - Common Stock", "2026-10-19"),
                    ("CD", "Chaince Digital Holdings Inc. - American Ordinary Shares", "2026-10-08")]:
        h = headlines_for_day(t, n, d)
        s = summarize(h)
        print(f"{t} {d}: {s['news_n']} headlines, kill={s['news_kill']} cats={s['news_cats']}")
        print("   ", s["news_top"][:300])
