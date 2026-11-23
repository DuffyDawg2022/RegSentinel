"""
recover_overwritten.py
======================
Get back the PDFs that the scraper overwrote.

THE PROBLEM
  The scraper named each file after the circular number on the page. That
  number is cut off at its first space ("CIR/MRD/DP/ 18/2017" is read as
  "CIR/MRD/DP"), so unrelated circulars shared a file name, and each download
  overwrote the one before. The log still says every one was downloaded, and
  it still holds each document's PDF address. scrape_audit.py counts them.

WHAT THIS DOES
  For every file name shared by several documents, the LAST one written is the
  PDF that is on disk, and it is left alone. Each of the others is downloaded
  again from the PDF address in the log, under a name made unique with a short
  code taken from its page address, and a new log row is added. The extraction
  step then reads the new files like any others.

  It reads only the log and downloads only public SEBI PDFs. It never deletes
  or changes an existing file, and it is safe to run again: documents already
  recovered are no longer shared, so they are not tried twice.

USAGE (inside the sebi_scraper folder)
    python recover_overwritten.py                  # plan only, downloads nothing
    python recover_overwritten.py --limit 5 --go   # try five first
    python recover_overwritten.py --go             # all of them

THEN
    python sebi_extract_text.py       # reads only the new files
    python sebi_build_index.py        # adds only the new chunks
    del bm25_index.pkl                # the keyword index rebuilds itself
"""
import argparse
import csv
import hashlib
import os
import sys
import time
from collections import Counter, defaultdict

import requests

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LOG = "sebi_download_log.csv"
FIELDS = ["category", "date", "title", "circular_no", "detail_url",
          "pdf_url", "local_path", "status"]
UA = "Mozilla/5.0 (RegSentinel-research-scraper)"   # the same one the scraper uses


def say(*a):
    print(*a, flush=True)


def read_log():
    with open(LOG, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_overwritten(rows):
    """Documents logged as downloaded whose file was later overwritten.

    Each document's real state is its LAST log row (a retried download appears
    more than once). Rows are grouped by file path; within a group, the last
    document written owns the file on disk and the earlier ones are lost."""
    latest, position = {}, {}
    for i, r in enumerate(rows):
        key = r.get("detail_url") or f"row{i}"
        latest[key], position[key] = r, i
    done = sorted((position[k], r) for k, r in latest.items()
                  if r.get("status") == "downloaded" and r.get("local_path"))
    by_path = defaultdict(list)
    for _i, r in done:
        by_path[r["local_path"]].append(r)
    lost = []
    for group in by_path.values():
        lost.extend(group[:-1])
    return lost


def unique_path(row):
    """The old name plus a short code from the page address, so it cannot clash."""
    old = row["local_path"]
    tag = hashlib.sha1(row["detail_url"].encode("utf-8")).hexdigest()[:8]
    stem = os.path.splitext(os.path.basename(old))[0]
    return os.path.join(os.path.dirname(old), f"{stem}__{tag}.pdf")


def fetch(session, url):
    """(bytes, None) for a real PDF, else (None, reason)."""
    last = "network error"
    for _attempt in range(3):
        try:
            resp = session.get(url, timeout=60)
            resp.raise_for_status()
            data = resp.content
            if b"%PDF" not in data[:1024]:
                return None, "the address did not return a PDF"
            return data, None
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, "status_code", "?")
            return None, f"HTTP {code}"            # retrying will not change it
        except (requests.exceptions.MissingSchema, requests.exceptions.InvalidURL):
            return None, "the address in the log is not valid"
        except Exception as e:
            last = f"network error: {type(e).__name__}"
            time.sleep(2)
    return None, last


def append_log(row):
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow({k: row.get(k, "") for k in FIELDS})


def main(argv=None, session=None):
    ap = argparse.ArgumentParser(description="Re-download the PDFs the scraper overwrote.")
    ap.add_argument("--go", action="store_true", help="Actually download. Without it, only a plan is shown.")
    ap.add_argument("--limit", type=int, default=0, help="Download at most N documents.")
    ap.add_argument("--pause", type=float, default=1.0, help="Seconds to wait between downloads.")
    args = ap.parse_args(argv)

    if not os.path.exists(LOG):
        say(f"Can't find {LOG}. Run this inside the sebi_scraper folder.")
        return

    lost = find_overwritten(read_log())
    say(f"{len(lost):,} documents were downloaded and then overwritten.")
    if not lost:
        return
    for cat, n in Counter(r.get("category") for r in lost).most_common():
        say(f"  {cat:<22}{n:>6,}")
    no_url = [r for r in lost if not r.get("pdf_url")]
    if no_url:
        say(f"  ({len(no_url):,} have no PDF address in the log and cannot be recovered this way)")
    todo = [r for r in lost if r.get("pdf_url")]
    if args.limit:
        todo = todo[:args.limit]

    if not args.go:
        say("\nExamples of what would be downloaded:")
        for r in todo[:4]:
            say(f"  {r.get('date') or '':<14}{(r.get('title') or '')[:52]}")
            say(f"      -> {unique_path(r)}")
        say("\nNothing was downloaded. Try five first:")
        say("    python recover_overwritten.py --limit 5 --go")
        return

    session = session or requests.Session()
    session.headers.update({"User-Agent": UA})
    ok, failed, reasons = 0, 0, Counter()
    say(f"\nDownloading {len(todo):,} public SEBI PDFs.\n")
    for i, r in enumerate(todo, 1):
        dest = unique_path(r)
        data, why = fetch(session, r["pdf_url"])
        label = (r.get("title") or "")[:52]
        if data is None:
            failed += 1
            reasons[why] += 1
            say(f"  [{i}/{len(todo)}] FAILED  {label}: {why}")
        else:
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            with open(dest, "wb") as f:
                f.write(data)
            append_log({**r, "local_path": dest, "status": "downloaded"})
            ok += 1
            say(f"  [{i}/{len(todo)}] saved   {os.path.basename(dest)}")
        time.sleep(args.pause)

    say(f"\n{ok:,} recovered, {failed:,} not.")
    for why, n in reasons.most_common():
        say(f"  {n:>4}  {why}")
    if failed:
        say("Documents that failed are tried again the next time you run this.")
        if any("403" in w for w in reasons):
            say("HTTP 403 means SEBI's site refused a plain download. Tell me and we")
            say("will fetch them through the browser, as the scraper does.")
    if ok:
        say("\nNext:")
        say("    python sebi_extract_text.py")
        say("    python sebi_build_index.py")
        say("    del bm25_index.pkl")


if __name__ == "__main__":
    main()
