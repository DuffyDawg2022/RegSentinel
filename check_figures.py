"""
check_figures.py
================
Apply the figure check to findings ALREADY SAVED, with no model and no waiting.

For every clause the tool called COMPLIANT it asks: does the model's explanation
quote a different figure from the clause (24 hours against 48, say)? Those are the
clauses the check would now send to review. Use it to see what the check does to a
past run before you run anything again, and to judge how many harmless flags it
adds.

USAGE (inside the sebi_scraper folder)
    python check_figures.py                    # the latest finished check
    python check_figures.py job_1793723005     # a specific one
    python check_figures.py --all              # also show the figures it read
"""
import argparse
import os
import sqlite3
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from sebi_figures import describe, extract_quantities, find_conflicts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis_id", nargs="?")
    ap.add_argument("--all", action="store_true", help="Show the figures read from every compliant clause.")
    args = ap.parse_args(argv)
    if not os.path.exists("regsentinel.db"):
        print("Can't open regsentinel.db. Run this inside the sebi_scraper folder.")
        return 2
    conn = sqlite3.connect("file:regsentinel.db?mode=ro", uri=True)
    aid = args.analysis_id or (conn.execute(
        "SELECT id FROM analyses WHERE status='done' ORDER BY started_at DESC, id DESC LIMIT 1").fetchone() or [None])[0]
    if not aid:
        print("No finished check found.")
        return 2
    rows = conn.execute("SELECT clause_index, clause_text, explanation, suggested_fix FROM findings "
                        "WHERE analysis_id=? AND status='COMPLIANT' ORDER BY clause_index", (aid,)).fetchall()
    flagged = 0
    print(f"Check {aid}: {len(rows)} clauses were called compliant.\n")
    for idx, clause, expl, fix in rows:
        notes = find_conflicts(clause, expl, fix)
        if notes:
            flagged += 1
            print(f"  clause {idx:<3} WOULD GO TO REVIEW")
            print(f"      {' '.join(clause.split())[:90]}")
            for n in notes:
                print(f"      -> {n}")
        elif args.all:
            figs = ", ".join(describe(k, v) for k, v in dict.fromkeys(extract_quantities(clause))) or "none"
            print(f"  clause {idx:<3} ok   figures in the clause: {figs}")
    print(f"\n{flagged} of {len(rows)} compliant clauses would be sent to review.")
    if flagged:
        print("Read each: the check cannot tell whether the clause or the explanation is right.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
