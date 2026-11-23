"""
test_passages.py
================
For each seeded error, is the passage that states the RIGHT rule among what the
search returns, and where does it rank? No model call, so it needs no Ollama.

  python test_passages.py seeded_policy_3.docx --scope listed_company > passages_3.txt

Why it matters. When a clause gets the wrong reason or a misleading fix, there
are two possible causes with different cures:
  - the right passage was NOT retrieved        -> fix the search or the chunking
  - the right passage WAS retrieved but ranked low, or the model picked another
                                               -> fix the ranking or the prompt

The rule phrases below are my reading of the SEBI texts. A phrase can be a few
words off, so a MISS is a prompt to read the printed passage, not a verdict.
"""
import argparse
import os
import re
import sys

from sebi_parse_document import parse_document
from sebi_run_document import load_retriever

# (snippet that identifies the clause, regex for the passage with the right rule, rule in words)
RULES = {
    "seeded_policy_3": [
        ("not later than twenty working days", r"start not later than twelve working days", "tendering period starts within 12 working days (reg 18(8))"),
        ("remain open for fifteen working days", r"remain open for ten working days", "tendering period stays open 10 working days (reg 18(8))"),
        ("entitled to withdraw their acceptance", r"not be entitled to withdraw", "no withdrawal once tendered (reg 18(9))"),
        ("free to sell shares of the target company", r"shall not sell shares of the target company", "acquirer may not sell during the offer period (reg 25(4))"),
        ("period of three months after the completion", r"six months after the completion|period of six months", "six months bar after a voluntary offer (reg 6(2))"),
        ("within thirty days from the end of the financial year", r"seven working days from the end of each financial year", "annual disclosure within 7 working days (reg 30)"),
    ],
    "seeded_policy_2": [
        ("one hundred and fifty days", r"maximum time gap of one hundred and twenty days", "board meeting gap 120 days (LODR reg 17(2))"),
        ("within two hours of the closure", r"thirty minutes from the closure of the meeting", "board outcome within 30 minutes (LODR reg 30)"),
        ("within sixty days of the end of each quarter", r"forty[- ]five days", "quarterly results within 45 days (LODR reg 33)"),
        ("within thirty days from the end of each quarter", r"twenty[- ]one days", "shareholding pattern within 21 days (LODR reg 31)"),
        ("within seven working days of the conclusion", r"two working days of (the )?conclusion of its general meeting", "voting results within 2 working days (LODR reg 44)"),
    ],
}


def clean(text):
    text = re.sub(r"\d*\[|\]", "", text or "")
    return re.sub(r"\s+", " ", text).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("document")
    ap.add_argument("--scope", default="listed_company")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.document))[0]
    if stem not in RULES:
        sys.exit(f"No rule phrases for {stem}. Known: {', '.join(RULES)}")

    kw = {}
    if args.scope:
        from sebi_scopes import get_exclusions
        ex = get_exclusions(args.scope) or []
        if ex:
            kw["exclude_titles"] = ex
    try:
        from sebi_versions import superseded_ids
        older = superseded_ids()
        if older:
            kw["exclude_docs"] = older
        kw["demote_historical"] = True
    except Exception:
        pass

    _collection, retriever = load_retriever()
    clauses = parse_document(args.document).clauses
    results = []

    for snippet, regex, rule in RULES[stem]:
        c = next((c for c in clauses if snippet in c.text.lower()), None)
        if c is None:
            print(f"(clause not found: {snippet})")
            continue
        docs, metas, _ids, _sim = retriever.search(c.text, top_k=30, candidates=30, **kw)
        rank = next((i + 1 for i, d in enumerate(docs) if re.search(regex, clean(d))), None)
        results.append((c.index + 1, rule, rank, docs, metas))
        print(f"  clause {c.index + 1} done", flush=True)

    print("\n" + "=" * 90)
    print("Where does the passage with the RIGHT rule rank? (the model sees the top 5)")
    print("=" * 90)
    seen5 = 0
    for n, rule, rank, docs, metas in results:
        where = "NOT in the top 30" if rank is None else f"rank {rank}"
        shown = "yes" if rank is not None and rank <= 5 else "NO"
        seen5 += shown == "yes"
        print(f"\nclause {n}: {rule}\n   right passage: {where}     model is shown it: {shown}")
        if rank != 1 and docs:
            print(f"   rank 1 instead: {(metas[0].get('title') or '')[:70]}")
            print(f"      {re.sub(chr(10), ' ', docs[0])[:160]}")
        if rank and rank > 1:
            print(f"   right one is: {(metas[rank - 1].get('title') or '')[:70]}")
    print("\n" + "=" * 90)
    print(f"The model is shown the right passage for {seen5} of {len(results)} seeded errors.")


if __name__ == "__main__":
    main()
