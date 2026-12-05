"""
Turn the latest scan (output/scans/latest.txt) into a phone-friendly web page.

Writes site/index.html (today) and site/archive/scan_YYYY-MM-DD.html, and rebuilds
site/archive/index.html from whatever archive pages exist. On GitHub the site folder
is the gh-pages branch, so old days are kept.
"""
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#16181d;--mute:#5d6470;--line:#e3e6eb;--red:#c0392b;--green:#1e8449;--accent:#2457c5;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a20;--ink:#e8eaee;--mute:#9aa1ad;--line:#262b33;--red:#ff6b5b;--green:#4cc38a;--accent:#7aa2ff;--warn:#e3b341}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0}h2{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:22px 0 8px}
.meta{color:var(--mute);font-size:13px}
.verdict{font-size:22px;font-weight:700;margin:14px 0;padding:14px;border-radius:10px;background:var(--card);border:1px solid var(--line)}
.verdict.sit{color:var(--warn)}.verdict.go{color:var(--red)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.card .tk{font-size:18px;font-weight:700}.card p{margin:4px 0}
.plan{font-weight:600}.flag{color:var(--warn)}.news{color:var(--mute);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:5px 4px;border-bottom:1px solid var(--line);vertical-align:top}
td.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
ul{padding-left:18px}a{color:var(--accent)}
"""


def parse(text):
    lines = text.splitlines()
    sec = {"header": [], "picks": [], "macro": [], "excluded": [], "checklist": []}
    cur = "header"
    for ln in lines:
        s = ln.strip()
        if s.startswith(("PICKS", "SIT OUT", "NO V3 SETUP")):
            cur = "picks"
        elif s.startswith("BACKUP PICKS"):
            sec["picks"].append(ln)
            continue
        elif s.startswith("MACRO"):
            cur = "macro"
        elif s.startswith("EXCLUDED GAINERS"):
            cur = "excluded"
            continue
        elif s.startswith("CHECKLIST"):
            cur = "checklist"
            continue
        elif s.startswith("WARNING"):
            sec["macro"].append(s)
            continue
        sec[cur].append(ln)
    return sec


def render(text, archive_link="archive/index.html"):
    s = parse(text)
    e = html.escape
    head = [x for x in s["header"] if x.strip()]
    title = head[0] if head else "SMG short scan"
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>SMG Short Scan</title><style>{CSS}</style></head><body><main>",
           f"<h1>SMG Short Scan</h1><div class='meta'>{e(title)}</div>"]
    for x in head[1:]:
        out.append(f"<div class='meta'>{e(x)}</div>")

    picks_txt = [x for x in s["picks"] if x.strip()]
    n_all = len([x for x in picks_txt if re.match(r"^\d+\.", x.strip())])
    if any(x.strip().startswith("SIT OUT") for x in picks_txt):
        out.append("<div class='verdict sit'>SIT OUT today. No eligible stock.</div>")
    elif any(x.strip().startswith("NO V3 SETUP") for x in picks_txt):
        out.append(f"<div class='verdict sit'>No V3 setup today. {n_all} backup short{'s' if n_all != 1 else ''}, lower conviction.</div>")
    else:
        out.append(f"<div class='verdict go'>{n_all} short{'s' if n_all != 1 else ''} today</div>")
    # pick cards are separated by dashed lines; a "BACKUP PICKS" line starts a new labeled group
    items, block = [], []
    for x in s["picks"]:
        t = x.strip()
        if set(t) == {"-"} or t.startswith("BACKUP PICKS"):
            if block:
                items.append(("card", block))
            block = []
            if t.startswith("BACKUP PICKS"):
                items.append(("h2", t))
        elif t.startswith(("Backtest of backups", "RANKED")):
            items.append(("note", t))
        elif t and not t.startswith(("PICKS", "NO V3 SETUP", "SIT OUT")):
            block.append(t)
    if block:
        items.append(("card", block))
    for kind, b in items:
        if kind == "h2":
            out.append(f"<h2>{e(b)}</h2>")
            continue
        if kind == "note":
            out.append(f"<p class='meta'>{e(b)}</p>")
            continue
        out.append("<div class='card'>")
        for i, x in enumerate(b):
            cls = "tk" if i == 0 else ("plan" if x.startswith(("PLAN", "SKIP", "COVER")) else
                                       "flag" if x.startswith("Flags") else
                                       "news" if re.match(r"^\d\d-\d\d \d\d:\d\d", x) or x.startswith("News") else "")
            out.append(f"<p class='{cls}'>{e(x)}</p>")
        out.append("</div>")

    if s["macro"]:
        out.append("<h2>Macro and warnings</h2>")
        out += [f"<p>{e(x.strip())}</p>" for x in s["macro"] if x.strip()]

    if s["excluded"]:
        out.append("<h2>Excluded gainers</h2><table>")
        for x in s["excluded"]:
            m = re.match(r"\s*(\S+)\s+([+-][\d.]+%)\s+\$\s*([\d.,]+)\s+(.*)", x)
            if m:
                out.append(f"<tr><td><b>{e(m[1])}</b></td><td class='n'>{e(m[2])}</td><td class='n'>${e(m[3])}</td><td>{e(m[4])}</td></tr>")
        out.append("</table>")

    if s["checklist"]:
        out.append("<h2>Checklist</h2><ul>")
        out += [f"<li>{e(x.strip())}</li>" for x in s["checklist"] if x.strip()]
        out.append("</ul>")
    out.append(f"<p class='meta'>Fake-money school simulation, not investing advice. <a href='{archive_link}'>Past scans</a></p>")
    out.append("</main></body></html>")
    return "\n".join(out)


def build(latest=ROOT / "output" / "scans" / "latest.txt"):
    text = latest.read_text()
    m = re.search(r"session (\d{4}-\d{2}-\d{2})", text)
    day = m[1] if m else "unknown"
    (SITE / "archive").mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(render(text))
    (SITE / "archive" / f"scan_{day}.html").write_text(render(text, archive_link="index.html"))
    pages = sorted((SITE / "archive").glob("scan_*.html"), reverse=True)
    items = "".join(f"<li><a href='{p.name}'>{p.stem[5:]}</a></li>" for p in pages)
    (SITE / "archive" / "index.html").write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Past Scans</title><style>{CSS}</style></head><body><main><h1>Past scans</h1><ul>{items}</ul>"
        f"<p><a href='../index.html'>Today</a></p></main></body></html>")
    (SITE / ".nojekyll").write_text("")
    print(f"site built for {day}: {SITE / 'index.html'}")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output" / "scans" / "latest.txt")
