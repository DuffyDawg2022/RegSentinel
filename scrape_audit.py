"""
scrape_audit.py
===============
How complete is the scrape? Reads sebi_download_log.csv (never changes it) and
prints, for each SEBI category:

    in log        documents the scraper found on the listing pages
    downloaded    PDFs saved
    no PDF        pages with no PDF on them (their text is on the web page)
    not a PDF     a link that did not lead to a real PDF
    failed        errors

It also shows how old the left-out pages are and how recent the newest
document is, so you can judge whether anything important is missing.

USAGE (inside the sebi_scraper folder):
    python scrape_audit.py
"""
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LOG = "sebi_download_log.csv"
# The scraper reads only this many listing pages per category unless told
# otherwise, 25 documents a page. A category sitting near 50 was probably cut off.
DEFAULT_CAP = 50


def say(*a):
    print(*a)


def parse_date(text):
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d-%m-%Y"):
        try:
            return datetime.strptime((text or "").strip(), fmt)
        except ValueError:
            pass
    m = re.search(r"(19|20)\d{2}", text or "")
    return datetime(int(m.group(0)), 1, 1) if m else None


def kind(status):
    s = (status or "").strip()
    if s == "downloaded":
        return "downloaded"
    if s == "no_pdf_iframe_found":
        return "no_pdf"
    if s == "not_a_pdf":
        return "not_pdf"
    return "failed"


def files_report(latest):
    """Do the downloads in the log match the files on disk and in the index?

    The scraper names a file after the circular number (or the title), so two
    documents with the same name write to the same path, and the second
    overwrites the first. The log still lists both as downloaded."""
    downloaded = [r for r in latest.values() if kind(r.get("status")) == "downloaded"]
    by_path = defaultdict(list)
    for r in downloaded:
        by_path[r.get("local_path") or "(no path)"].append(r)
    shared = {p: rs for p, rs in by_path.items() if len(rs) > 1}
    overwritten = sum(len(rs) - 1 for rs in shared.values())
    present = [p for p in by_path if os.path.exists(p)]
    absent = [p for p in by_path if not os.path.exists(p)]

    extracted = set()
    if os.path.exists("sebi_extract_log.csv"):
        with open("sebi_extract_log.csv", newline="", encoding="utf-8") as f:
            extracted = {row["local_path"] for row in csv.DictReader(f)}
    not_indexed = [p for p in present if p not in extracted]

    say("")
    say("Do the downloads match the files?")
    say(f"  Logged as downloaded                 {len(downloaded):>7,}")
    say(f"  Distinct file names                  {len(by_path):>7,}")
    say(f"  Files present on disk                {len(present):>7,}")
    say(f"  Files read for the index             {len(extracted & set(by_path)):>7,}")
    if overwritten:
        say(f"\n  {overwritten:,} documents share a file name with another document, so a later")
        say("  download overwrote their PDF. The log still has their web addresses.")
        say("  Examples (one file name, several documents):")
        for path, rs in sorted(shared.items(), key=lambda kv: -len(kv[1]))[:3]:
            say(f"    {os.path.basename(path)}")
            for r in rs[:3]:
                say(f"        {r.get('date') or '':<14}{(r.get('title') or '')[:58]}")
    if absent:
        say(f"\n  {len(absent):,} logged files are not on disk (deleted, moved or never saved).")
    if not_indexed:
        say(f"\n  {len(not_indexed):,} files on disk have not been read for the index yet.")
        say("  Run:  python sebi_extract_text.py   (it only reads the new ones)")
    if not (overwritten or absent or not_indexed):
        say("  Everything matches.")


def main():
    if not os.path.exists(LOG):
        say(f"Can't find {LOG}. Run this inside the sebi_scraper folder.")
        return

    # The log is append-only: a document retried later has more than one row,
    # and the last row is its real state.
    latest = {}
    with open(LOG, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            latest[row.get("detail_url") or id(row)] = row

    cats = defaultdict(Counter)
    html_only_years = Counter()
    html_only_titles = []
    newest = oldest = None
    for row in latest.values():
        k = kind(row.get("status"))
        cat = row.get("category") or "(none)"
        cats[cat]["in log"] += 1
        cats[cat][k] += 1
        d = parse_date(row.get("date"))
        if k == "downloaded" and d:
            newest = d if newest is None or d > newest else newest
            oldest = d if oldest is None or d < oldest else oldest
        if k == "no_pdf":
            if d:
                html_only_years[d.year] += 1
            html_only_titles.append((row.get("date") or "", (row.get("title") or "")[:70]))

    total = Counter()
    for c in cats.values():
        total.update(c)

    say(f"{'Category':<22}{'In log':>8}{'Downloaded':>12}{'No PDF':>9}{'Not PDF':>9}{'Failed':>8}")
    for cat in sorted(cats, key=lambda c: -cats[c]["in log"]):
        c = cats[cat]
        flag = "  <- near the 50-document default limit" if 40 <= c["in log"] <= DEFAULT_CAP else ""
        say(f"{cat:<22}{c['in log']:>8,}{c['downloaded']:>12,}{c['no_pdf']:>9,}{c['not_pdf']:>9,}{c['failed']:>8,}{flag}")
    say(f"{'All categories':<22}{total['in log']:>8,}{total['downloaded']:>12,}{total['no_pdf']:>9,}{total['not_pdf']:>9,}{total['failed']:>8,}")

    files_report(latest)

    say("")
    if newest:
        say(f"Documents saved range from {oldest:%b %d, %Y} to {newest:%b %d, %Y}.")
    if total["no_pdf"]:
        buckets = Counter()
        for y, n in html_only_years.items():
            buckets["before 2000" if y < 2000 else "2000 to 2007" if y < 2008
                    else "2008 to 2014" if y < 2015 else "2015 or later"] += n
        say(f"\nLeft out because the page has no PDF: {total['no_pdf']:,}")
        for b in ("before 2000", "2000 to 2007", "2008 to 2014", "2015 or later"):
            if buckets[b]:
                say(f"  {b:<14}{buckets[b]:>6,}")
        say("  Their text is on the web page itself, so it can still be collected.")
        say("  Examples:")
        for date, title in sorted(html_only_titles)[:4]:
            say(f"    {date:<14}{title}")
    if total["failed"]:
        say(f"\n{total['failed']:,} documents failed. Running the scraper again retries them.")
    say("\nThe log only covers what the scraper found. Documents it never listed (a")
    say("category cut off at the page limit, or published since you scraped) are not")
    say("counted here; the page limit is the first thing to rule out.")


if __name__ == "__main__":
    main()
