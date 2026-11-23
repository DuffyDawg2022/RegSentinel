"""
sebi_eval_analysis.py
=====================
Evaluate the ANALYSIS stage: what the model does once it has been handed
retrieved passages.

This is the companion to sebi_eval_retrieval.py. Design doc §6.2 requires
the two be tracked separately, because a wrong finding can come from the
retriever handing over the wrong clause or from the model misreading the
right one, and you cannot fix what you cannot distinguish.

WHAT IT REPORTS:
  accuracy by group   clear_violation / compliant / ambiguous /
                      out_of_scope, because the four failure modes have
                      very different costs and a single average hides
                      which one is happening.
  unacceptable        answers listed in must_not_be — a COMPLIANT verdict
                      on a clear violation, or a fabricated finding on
                      canteen hours. These are worse than being wrong;
                      they are wrong in the direction that misleads.
  citation integrity  how often a finding arrives with a verified
                      citation, and how often one was rejected. The
                      rejection count should be zero or near it; anything
                      else means the model is inventing passage numbers.

USAGE:
    python sebi_eval_analysis.py
    python sebi_eval_analysis.py --model qwen2.5:3b     # 8GB baseline
    python sebi_eval_analysis.py --verbose              # show each case
"""

import argparse
import sys
import time
from collections import defaultdict

from sebi_analyze import analyze_clause
from sebi_clause_testset import CLAUSE_TESTS
from sebi_config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, RERANK_MODEL
from sebi_retriever import BM25Index, HybridRetriever

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_MODEL = "qwen2.5:7b"


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text, flush=True)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Evaluate the analysis stage.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder
        import chromadb
    except ImportError as e:
        safe_print(f"Missing dependency: {e}")
        return

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        safe_print(f"No index in ./{CHROMA_DIR}/. Run sebi_build_index.py first.")
        return

    safe_print(f"Index : {collection.count():,} chunks")
    safe_print(f"Model : {args.model}")
    safe_print("Loading retrieval models ...")

    embedder = SentenceTransformer(EMBED_MODEL)
    try:
        reranker = CrossEncoder(RERANK_MODEL)
    except Exception:
        reranker = None
    try:
        bm25 = BM25Index.load_or_build(quiet=True)
    except Exception:
        bm25 = None
    retriever = HybridRetriever(collection, embedder, bm25=bm25, reranker=reranker)

    safe_print(f"\nAnalysing {len(CLAUSE_TESTS)} clauses "
               f"(each needs a model call; allow a few minutes) ...\n")

    by_group = defaultdict(lambda: {"n": 0, "ok": 0, "bad": 0})
    unacceptable = []
    cited = 0
    citation_rejected = 0
    expected_citation = 0
    started = time.time()

    for i, case in enumerate(CLAUSE_TESTS, 1):
        finding, docs, metas = analyze_clause(
            case["clause"], retriever, args.model, args.top_k
        )
        status = finding.status
        group = case["group"]

        acceptable = status in case["expected_status"]
        is_bad = status in case.get("must_not_be", [])

        by_group[group]["n"] += 1
        if acceptable:
            by_group[group]["ok"] += 1
        if is_bad:
            by_group[group]["bad"] += 1
            unacceptable.append((case, status, finding))

        # Citation integrity, counted only where a citation is expected.
        if status in ("COMPLIANT", "NON_COMPLIANT", "NEEDS_REVIEW"):
            expected_citation += 1
            if finding.cited_text:
                cited += 1
        if any("citation rejected" in w or "cited no passage" in w
               or "non-numeric" in w for w in finding.warnings):
            citation_rejected += 1

        mark = "ok  " if acceptable else ("BAD " if is_bad else "off ")
        safe_print(f"  [{mark}] {status:<15} {case['note'][:46]}")

        if args.verbose:
            safe_print(f"          clause : {case['clause'][:66]}")
            if finding.explanation:
                safe_print(f"          says   : {finding.explanation[:66]}")
            if finding.cited_title:
                safe_print(f"          cites  : {finding.cited_title[:60]}")
            for w in finding.warnings:
                safe_print(f"          warn   : {w[:66]}")
            safe_print("")

    elapsed = time.time() - started
    total = len(CLAUSE_TESTS)
    total_ok = sum(g["ok"] for g in by_group.values())
    total_bad = sum(g["bad"] for g in by_group.values())

    safe_print(f"\n{'=' * 56}")
    safe_print("ANALYSIS QUALITY")
    safe_print(f"{'=' * 56}")
    safe_print(f"  acceptable    {total_ok}/{total}  ({total_ok / total:.0%})")
    safe_print(f"  unacceptable  {total_bad}/{total}  ({total_bad / total:.0%})")
    safe_print(f"  {elapsed / total:.1f}s per clause "
               f"({elapsed:.0f}s total, model {args.model})")

    safe_print(f"\n{'-' * 56}")
    safe_print("BY GROUP")
    safe_print(f"{'-' * 56}")
    for group in ("clear_violation", "compliant", "ambiguous", "out_of_scope"):
        g = by_group.get(group)
        if not g:
            continue
        rate = g["ok"] / g["n"]
        note = f"   {g['bad']} unacceptable" if g["bad"] else ""
        safe_print(f"  {group:<17} {rate:6.0%}  ({g['ok']}/{g['n']}){note}")

    safe_print(f"\n{'-' * 56}")
    safe_print("CITATION INTEGRITY")
    safe_print(f"{'-' * 56}")
    if expected_citation:
        safe_print(f"  findings with a verified citation  "
                   f"{cited}/{expected_citation}")
    safe_print(f"  citations rejected by verification  {citation_rejected}")
    if citation_rejected:
        safe_print("  (non-zero means the model referenced passages it was not")
        safe_print("   shown — the fabrication §6.1 guards against, caught here)")

    if unacceptable:
        safe_print(f"\n{'-' * 56}")
        safe_print(f"UNACCEPTABLE ANSWERS  ({len(unacceptable)})")
        safe_print(f"{'-' * 56}")
        for case, status, finding in unacceptable:
            safe_print(f"  said {status} — should never be that")
            safe_print(f"    clause : {case['clause'][:62]}")
            safe_print(f"    why    : {case['note'][:62]}")
            if finding.explanation:
                safe_print(f"    model  : {finding.explanation[:62]}")
            safe_print("")

    safe_print("\nout_of_scope is the one to watch: a finding invented on ordinary")
    safe_print("business text is the failure mode §6.1 exists to prevent.")


if __name__ == "__main__":
    main()
