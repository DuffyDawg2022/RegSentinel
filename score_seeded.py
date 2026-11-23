"""
score_seeded.py
===============
Score a finished check of seeded_policy against its answer key.

The test policy has six clauses with a number changed on purpose (the trading
window reopening after 24 hours instead of 48, and so on), four clauses that
are correct as written, one that has nothing to do with securities, and one
vague one. This compares what the tool said with what is true, so the result
is a count, not an impression.

USAGE (inside the sebi_scraper folder, after checking seeded_policy.docx)
    python score_seeded.py                  # the latest finished check
    python score_seeded.py job_1793722102   # a specific one

HOW A CLAUSE IS SCORED
  seeded violation   CAUGHT  if the tool called it a possible violation, AND its
                             own explanation or fix mentions what is really wrong
                             (the key lists the words). A violation called for a
                             different reason is "right label, wrong reason": the
                             fix it suggests may even make things worse.
                     FLAGGED if it sent it to review (a person would still look)
                     MISSED  if it called it compliant or not applicable
  correct clause     ok      if called compliant
                     review  if sent to review (noise, but harmless)
                     FALSE ALARM if called a possible violation
  unrelated clause   ok      if called not applicable
  vague clause       ok      unless called a possible violation

The key was written from memory of the SEBI (Prohibition of Insider Trading)
Regulations, 2015. If the tool disagrees with it, read the passage it cited
before deciding which of them is wrong.
"""
import argparse
import json
import os
import sqlite3
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DB_PATH = "regsentinel.db"
KEY_PATH = "seeded_policy_key.json"


def say(*a):
    print(*a)


def norm(text):
    return " ".join((text or "").lower().split())


def mentions(words, *texts):
    blob = norm(" ".join(t or "" for t in texts))
    return any(norm(w) in blob for w in words)


def verdict(expected, status, cited, words=None, said=()):
    """(short result, category) for one clause."""
    if expected == "violation":
        if status == "NON_COMPLIANT":
            if words and not mentions(words, *said):
                return "right label, WRONG REASON: read it", "wrong_reason"
            return "CAUGHT", "caught"
        if status == "NEEDS_REVIEW":
            return "FLAGGED for review", "flagged"
        return "MISSED", "missed"
    if expected == "compliant":
        if status == "COMPLIANT":
            return "ok", "ok"
        if status == "NEEDS_REVIEW":
            return "sent to review", "review"
        if status == "NON_COMPLIANT":
            return "FALSE ALARM", "false_alarm"
        return status.lower(), "other"
    if expected == "not_applicable":
        return ("ok", "ok") if status == "NOT_APPLICABLE" else (f"called {status.lower()}", "invented")
    # ambiguous
    return ("called a violation", "false_alarm") if status == "NON_COMPLIANT" else ("ok", "ok")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score a check of the seeded policy.")
    ap.add_argument("analysis_id", nargs="?")
    ap.add_argument("--key", default=KEY_PATH)
    args = ap.parse_args(argv)

    if not os.path.exists(args.key):
        say(f"Can't find {args.key}. Put it in this folder.")
        return 2
    key = json.load(open(args.key, encoding="utf-8"))["clauses"]
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    except sqlite3.Error:
        say(f"Can't open {DB_PATH}. Run this inside the sebi_scraper folder.")
        return 2
    aid = args.analysis_id
    if not aid:
        row = conn.execute("SELECT id FROM analyses WHERE status='done' ORDER BY started_at DESC, id DESC LIMIT 1").fetchone()
        if not row:
            say("No finished check found. Check seeded_policy.docx first.")
            return 2
        aid = row[0]
    rows = conn.execute("SELECT clause_index, clause_text, status, cited_title, cited_text, explanation, suggested_fix FROM findings "
                        "WHERE analysis_id=? ORDER BY clause_index", (aid,)).fetchall()
    if not rows:
        say(f"{aid} has no findings.")
        return 2

    results = []
    for k in key:
        snip = norm(k["snippet"])
        match = [r for r in rows if snip in norm(r[1])]
        if len(match) != 1:
            results.append((k, None, "NOT FOUND" if not match else "AMBIGUOUS", "missing"))
            continue
        _i, _text, status, title, cited, explanation, fix = match[0]
        text, cat = verdict(k["expected"], status, cited, k.get("reason_words"), (explanation, fix))
        results.append((k, (status, title, cited), text, cat))

    say(f"Check {aid}: {len(rows)} clauses judged.\n")
    groups = [("violation", "Seeded violations (a number was changed on purpose)"),
              ("compliant", "Correct clauses (should pass)"),
              ("not_applicable", "Unrelated clause (nothing to find)"),
              ("ambiguous", "Vague clause (no right answer)")]
    for exp, heading in groups:
        say(heading)
        for k, got, text, _cat in results:
            if k["expected"] != exp:
                continue
            if got is None:
                say(f"  {k['id']:>2}  {k['label'][:46]:<46}  {text}")
                continue
            status, title, cited = got
            src = "" if cited else "  (no regulation text supports it)"
            say(f"  {k['id']:>2}  {k['label'][:46]:<46}  {text}{src}")
        say("")

    count = lambda exp, cat: sum(1 for k, _g, _t, c in results if k["expected"] == exp and c == cat)
    n_viol = sum(1 for k, *_ in results if k["expected"] == "violation")
    n_ok = sum(1 for k, *_ in results if k["expected"] == "compliant")
    say("=" * 66)
    say(f"Seeded violations: {n_viol}")
    say(f"  caught, for the right reason   : {count('violation', 'caught')}")
    say(f"  called a violation, wrong reason: {count('violation', 'wrong_reason')}")
    say(f"  flagged for review             : {count('violation', 'flagged')}")
    say(f"  missed                         : {count('violation', 'missed')}")
    say(f"  a person would look at         : {count('violation', 'caught') + count('violation', 'wrong_reason') + count('violation', 'flagged')} of {n_viol}")
    say(f"Correct clauses: {n_ok}")
    say(f"  passed                         : {count('compliant', 'ok')}")
    say(f"  sent to review                 : {count('compliant', 'review')}")
    say(f"  called a violation (false alarm): {count('compliant', 'false_alarm')}")
    extra = [t for k, _g, t, c in results if k["expected"] in ("not_applicable", "ambiguous") and c != "ok"]
    say("Unrelated and vague clauses       : " + ("all handled sensibly" if not extra else "; ".join(extra)))
    say("=" * 66)
    say("Read the passage the tool cited for each clause before trusting either side.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
