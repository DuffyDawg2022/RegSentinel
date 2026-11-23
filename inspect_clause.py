"""
inspect_clause.py
=================
Show what the search actually retrieved for one clause of a saved analysis,
and what the model said about it.

Use it when a finding looks wrong or comes back UNVERIFIED. It answers the
questions a report cannot: which five passages did the model see, was the
relevant regulation among them, and does a particular figure ("60 days")
appear anywhere in the text the model was given?

USAGE (inside the sebi_scraper folder; the first run loads the models):
    python inspect_clause.py 5                    # clause 5, latest analysis
    python inspect_clause.py 5 --find "60 days"   # is that phrase in what it saw?
    python inspect_clause.py 5 --head 400         # search with only the first 400 characters
    python inspect_clause.py 24 --scope listed_company   # skip other kinds of entity
    python inspect_clause.py 5 job_1791644289     # a specific analysis

--head only changes the SEARCH, to test whether a long clause is getting
in the way of retrieval. The saved verdict was made from the whole clause.
"""
import argparse
import sqlite3
import sys
import textwrap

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


def norm(text):
    return " ".join((text or "").split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clause_index", type=int)
    ap.add_argument("analysis_id", nargs="?")
    ap.add_argument("--find", action="append", default=[],
                    help="Phrase to look for in the retrieved passages. "
                         "May be given more than once.")
    ap.add_argument("--head", type=int, default=0,
                    help="Search with only the first N characters of the clause.")
    ap.add_argument("--scope", default=None,
                    help="Filing type: skip regulations written for other kinds "
                         "of entity (see sebi_scopes.py). Try: listed_company")
    ap.add_argument("--all-versions", action="store_true",
                    help="Also search older versions of master circulars and regulations "
                         "(by default only the current version is searched).")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    from sebi_scopes import get_exclusions
    try:
        exclusions = get_exclusions(args.scope)
    except ValueError as e:
        say(str(e))
        return

    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    except sqlite3.Error:
        say(f"Can't open {DB_PATH}. Run this inside the sebi_scraper folder.")
        return

    aid = args.analysis_id
    if not aid:
        row = conn.execute("SELECT id FROM analyses WHERE status='done' "
                           "ORDER BY started_at DESC LIMIT 1").fetchone()
        if not row:
            say("No finished analysis found. Run sebi_run_document.py first.")
            return
        aid = row[0]

    row = conn.execute(
        "SELECT clause_text, status, explanation, cited_title FROM findings "
        "WHERE analysis_id=? AND clause_index=?",
        (aid, args.clause_index)).fetchone()
    if not row:
        lo, hi = conn.execute(
            "SELECT MIN(clause_index), MAX(clause_index) FROM findings "
            "WHERE analysis_id=?", (aid,)).fetchone()
        say(f"No clause {args.clause_index} in {aid} (it has {lo} to {hi}).")
        return
    clause, status, explanation, cited_title = row

    query = clause[:args.head] if args.head > 0 else clause

    say(f"Analysis {aid}, clause {args.clause_index}")
    say("")
    say("CLAUSE")
    for line in textwrap.wrap(norm(clause), width=74)[:6]:
        say(f"  {line}")
    if len(norm(clause)) > 6 * 74:
        say(f"  ... ({len(norm(clause))} characters in all)")
    say("")
    say(f"SAVED VERDICT: {status}"
        + (f"  | cited: {norm(cited_title)[:60]}" if cited_title else "  | no citation"))
    say(f"  model said: {norm(explanation)[:200]}")
    say("")

    # Imported here so that reading a saved analysis above never needs the
    # models; only the search below does.
    from sebi_run_document import load_retriever
    _collection, retriever = load_retriever()
    older_kw = {}
    if not args.all_versions:
        from sebi_versions import superseded_ids
        older = superseded_ids()
        older_kw["demote_historical"] = True
        if older:
            older_kw["exclude_docs"] = older
        say(f"VERSIONS: current only ({len(older):,} older documents hidden; "
            f"passages about what a provision used to say are moved last)")
    docs, metas, _ids, _sim = retriever.search(
        query, top_k=args.top_k, candidates=30,
        exclude_titles=exclusions or None,
        **older_kw)

    note = (f"first {args.head} characters of the clause"
            if args.head > 0 else f"the whole clause ({len(norm(query))} characters)")
    if args.scope and exclusions:
        say(f"SCOPE: {args.scope} (regulations written for other kinds of "
            f"entity are skipped)")
    say(f"SEARCH USED {note}. The model saw these {len(docs)} passages:")
    say("=" * 74)
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        say(f"[{chr(ord('A') + i)}] {norm(meta.get('title'))[:84]}")
        for line in textwrap.wrap(norm(doc), width=70)[:3]:
            say(f"      | {line}")
        say("-" * 74)

    for phrase in args.find:
        needle = norm(phrase).lower()
        found = [(chr(ord("A") + i), norm(d)) for i, d in enumerate(docs)
                 if needle in norm(d).lower()]
        where = ", ".join(label for label, _ in found) or "none of the passages"
        say(f"'{phrase}' appears in: {where}")
        # The surrounding words show what the figure is actually about.
        for label, text in found:
            at = text.lower().find(needle)
            lo, hi = max(0, at - 90), min(len(text), at + len(needle) + 90)
            say(f"   [{label}] {'...' if lo else ''}{text[lo:hi]}"
                f"{'...' if hi < len(text) else ''}")


if __name__ == "__main__":
    main()
