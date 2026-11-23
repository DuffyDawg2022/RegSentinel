"""
record_retrieval.py
===================
Record what retrieval returns, with scores, for every clause the tool has judged.

WHY
  The database keeps only the one passage the model cited. To decide whether the
  tool can recognise "no rule applies", or notice that the right rule was
  retrieved but not chosen, we need to see ALL the passages the model was shown,
  and how relevant the reranker thought each one was. This replays retrieval for:

    - every distinct clause in your saved checks (Infosys, both seeded policies,
      anything else), with the same filing-type setting it was run with,
    - the 17 benchmark clauses, which include "nothing governs this" decoys,
    - the 20 retrieval test questions and the out-of-domain controls.

  It does not call the language model, so it needs no Ollama and takes a few
  minutes. Nothing is written to the database.

USAGE (inside the sebi_scraper folder)
    set CUDA_VISIBLE_DEVICES=-1
    python record_retrieval.py                  # writes retrieval_dump.json
    python record_retrieval.py --passages 6     # fewer passages, smaller file

The file holds public regulation text and clause wording from your own test
policies. It contains no filing other than those.
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DB_PATH = "regsentinel.db"
MAX_TEXT = 1200


def say(*a):
    print(*a, flush=True)


def norm(t):
    return " ".join((t or "").split())


def saved_clauses(conn):
    """{(text, scope): item} for every clause with a real verdict in a finished check."""
    items = {}
    rows = conn.execute(
        "SELECT a.id, a.model, d.filename, f.clause_index, f.clause_text, f.status, "
        "f.cited_title, f.cited_text, f.explanation, f.warnings "
        "FROM findings f JOIN analyses a ON a.id = f.analysis_id "
        "LEFT JOIN documents d ON d.id = a.document_id "
        "WHERE a.status = 'done' ORDER BY a.started_at, f.clause_index").fetchall()
    for aid, model, fname, idx, text, status, ctitle, ctext, expl, warns in rows:
        if "could not reach the local model" in (warns or ""):
            continue                                   # an empty verdict, not a result
        scope = model.split("@", 1)[1] if model and "@" in model else None
        key = (norm(text), scope)
        item = items.setdefault(key, {"kind": "clause", "text": text, "scope": scope, "document": fname, "saved": []})
        item["saved"].append({"analysis": aid, "clause_index": idx, "status": status, "cited_title": ctitle,
                              "cited_text_start": (ctext or "")[:240], "explanation": expl})
    return list(items.values())


def replay(retriever, text, scope, top_k, current_only=True):
    kw = {}
    if scope:
        from sebi_scopes import get_exclusions
        ex = get_exclusions(scope)
        if ex:
            kw["exclude_titles"] = ex
    if current_only:
        from sebi_versions import superseded_ids
        older = superseded_ids()
        if older:
            kw["exclude_docs"] = older
        kw["demote_historical"] = True
    docs, metas, ids, top_sim = retriever.search(text, top_k=top_k, candidates=30, **kw)
    scores = list(getattr(retriever, "last_scores", []) or [])
    passages = []
    for i, (d, m, cid) in enumerate(zip(docs, metas, ids)):
        passages.append({"rank": i + 1, "id": cid, "title": m.get("title", ""), "category": m.get("category", ""),
                         "date": m.get("date", ""), "score": scores[i] if i < len(scores) else None,
                         "text": (d or "")[:MAX_TEXT]})
    return {"top_sim": float(top_sim), "passages": passages}


def build_items(conn, with_benchmark=True, with_retrieval_tests=True):
    items = saved_clauses(conn)
    if with_benchmark:
        try:
            from sebi_clause_testset import CLAUSE_TESTS
            for c in CLAUSE_TESTS:
                items.append({"kind": "benchmark", "text": c["clause"], "scope": None,
                              "group": c.get("group"), "expected_status": c.get("expected_status"),
                              "must_not_be": c.get("must_not_be"), "note": c.get("note")})
        except Exception as e:
            say(f"  (benchmark clauses not included: {e})")
    if with_retrieval_tests:
        try:
            from sebi_testset import TEST_QUERIES
            for q in TEST_QUERIES:
                items.append({"kind": "control" if q.get("expect_no_answer") else "retrieval_test",
                              "text": q["query"], "scope": None, "correct_chunk_ids": q.get("correct_chunk_ids", []),
                              "note": q.get("note"), "difficulty": q.get("difficulty")})
        except Exception as e:
            say(f"  (retrieval questions not included: {e})")
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description="Record retrieval results and scores.")
    ap.add_argument("--out", default="retrieval_dump.json")
    ap.add_argument("--passages", type=int, default=10, help="Passages kept per clause (the judge sees 5).")
    args = ap.parse_args(argv)

    if not os.path.exists(DB_PATH):
        say(f"Can't open {DB_PATH}. Run this inside the sebi_scraper folder.")
        return 2
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    items = build_items(conn)
    kinds = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    say(f"{len(items)} items to replay: " + ", ".join(f"{n} {k}" for k, n in kinds.items()))

    say("Loading retrieval models ...")
    from sebi_run_document import load_retriever
    _emb, retriever = load_retriever()
    chunks = None
    try:
        chunks = retriever.collection.count()
    except Exception:
        pass

    started = time.time()
    done = []
    try:
        for n, it in enumerate(items, 1):
            it.update(replay(retriever, it["text"], it["scope"], args.passages))
            done.append(it)
            if n % 10 == 0 or n == len(items):
                say(f"  {n}/{len(items)}   {time.time() - started:.0f}s")
    except KeyboardInterrupt:
        say("\nStopped early; writing what was recorded.")

    out = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "index_chunks": chunks,
           "top_k_kept": args.passages, "items": done}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    say(f"\nWrote {len(done)} items to {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB).")
    say("Attach that file to your next message.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
