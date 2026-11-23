"""
show_compliant.py
=================
Spot-check the COMPLIANT verdicts from a saved analysis.

Why this exists: the report only prints findings that need attention, so
the COMPLIANT ones are never read. A wrong "compliant" is the worst error
a compliance tool can make, and nobody sees it. Every COMPLIANT finding
carries a citation (one without would have been downgraded), so the check
is a human one: does the cited text really govern the clause, and does it
really support "compliant"?

Prints a short summary first (which regulations were cited, and how
often), then the first few findings in detail.

USAGE (inside the sebi_scraper folder):
    python show_compliant.py                  # latest finished analysis
    python show_compliant.py job_1791643362   # a specific one
    python show_compliant.py --limit 10       # show more in detail
    python show_compliant.py --all            # show every one
    python show_compliant.py --status NON_COMPLIANT
"""
import argparse
import sqlite3
import sys
import textwrap
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DB_PATH = "regsentinel.db"


def say(text=""):
    try:
        print(text)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"))


def one_line(text, n):
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis_id", nargs="?")
    ap.add_argument("--status", default="COMPLIANT")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    except sqlite3.Error:
        say(f"Can't open {DB_PATH}. Run this inside the sebi_scraper folder.")
        return

    aid = args.analysis_id
    if not aid:
        row = conn.execute(
            "SELECT id FROM analyses WHERE status='done' "
            "ORDER BY started_at DESC LIMIT 1").fetchone()
        if not row:
            say("No finished analysis found. Run sebi_run_document.py first.")
            return
        aid = row[0]

    rows = conn.execute(
        "SELECT clause_index, clause_text, explanation, cited_title, cited_text "
        "FROM findings WHERE analysis_id=? AND status=? ORDER BY clause_index",
        (aid, args.status.upper())).fetchall()

    if not rows:
        say(f"No {args.status.upper()} findings in {aid}.")
        return

    cited = [r for r in rows if r[4]]
    say(f"Analysis {aid}: {len(rows)} {args.status.upper()} findings, "
        f"{len(cited)} with a citation")
    say("")
    say("Cited regulations (how often):")
    counts = Counter(one_line(r[3], 86) for r in cited)
    for title, n in counts.most_common():
        say(f"  {n:>3}  {title}")
    say("")
    say("Ask of each one: does that regulation actually govern this clause?")
    say("")

    shown = rows if args.all else rows[: args.limit]
    say("=" * 74)
    for idx, clause, expl, title, ctext in shown:
        say(f"[clause {idx}] {one_line(clause, 150)}")
        say(f"  model said : {one_line(expl, 150)}")
        if ctext:
            say(f"  cited      : {one_line(title, 72)}")
            for line in textwrap.wrap(one_line(ctext, 260), width=68)[:4]:
                say(f"      | {line}")
        else:
            say("  cited      : (none)")
        say("-" * 74)
    if len(shown) < len(rows):
        say(f"({len(rows) - len(shown)} more; use --all or --limit N)")


if __name__ == "__main__":
    main()
