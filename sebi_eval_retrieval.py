"""
sebi_eval_retrieval.py
======================
Measure retrieval quality with numbers instead of impressions.

WHY THIS EXISTS:
  The design doc (§6.2) requires retrieval to be evaluated separately
  from model quality: "a low overall score could be a retrieval problem,
  a model problem, or both. Conflating the two wastes debugging time."

  It also settles configuration questions with evidence rather than
  argument: does reranking help, is keyword search worth it, is a bigger
  embedding model worth its download. Run before and after a change.

SCORING IS BY CHUNK ID.
  Correctness means retrieving the exact chunk the question was written
  from. Earlier versions inferred correctness from phrases in the text,
  which was wrong three separate ways (see sebi_testset.py). Exact ids
  remove the ambiguity entirely.

WHAT IT REPORTS:
  recall@k     fraction of queries where the correct chunk is in the top
               k. recall@5 matters most: if the right clause isn't in
               the top 5, the model downstream cannot cite it.
  MRR          mean reciprocal rank. 1.0 = always first.
  by difficulty  the same figures split by how hard each query is,
               because one blended number hides where the system breaks.
  controls     queries with no correct answer in the corpus. Vector
               search returns its nearest neighbours regardless, so these
               can't be scored on recall. What they show is whether an
               irrelevant query scores as highly as a real one — if so,
               similarity is not usable as a confidence signal.

USAGE:
    python sebi_eval_retrieval.py                       # full pipeline
    python sebi_eval_retrieval.py --no-rerank           # measure reranker
    python sebi_eval_retrieval.py --no-bm25             # measure keyword search
    python sebi_eval_retrieval.py --no-rerank --no-bm25 # vector only
    python sebi_eval_retrieval.py --verbose             # per-query detail
"""

import argparse
import sys
from collections import defaultdict

from sebi_config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, RERANK_MODEL
from sebi_retriever import BM25Index, HybridRetriever
from sebi_testset import TEST_QUERIES, acceptable_ids

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"))


def evaluate(retriever, k_values, candidates, verbose, exclude_docs=None, current_only=False):
    extra = {}
    if exclude_docs:
        extra["exclude_docs"] = exclude_docs
    if current_only:
        extra["demote_historical"] = True
    max_k = max(k_values)
    scored = [q for q in TEST_QUERIES if not q.get("expect_no_answer")]
    controls = [q for q in TEST_QUERIES if q.get("expect_no_answer")]

    recall_hits = {k: 0 for k in k_values}
    reciprocal_ranks = []
    by_difficulty = defaultdict(lambda: {"n": 0, "found_at_5": 0})
    failures = []
    in_domain_sims = []

    for case in scored:
        want = acceptable_ids(case)
        docs, metas, ids, top_sim = retriever.search(
            case["query"], top_k=max_k, candidates=candidates, **extra
        )
        in_domain_sims.append(top_sim)

        first_hit = None
        for i, cid in enumerate(ids, 1):
            if cid in want:
                first_hit = i
                break

        for k in k_values:
            if first_hit is not None and first_hit <= k:
                recall_hits[k] += 1
        reciprocal_ranks.append(1.0 / first_hit if first_hit else 0.0)

        diff = case.get("difficulty", "unspecified")
        by_difficulty[diff]["n"] += 1
        if first_hit is not None and first_hit <= 5:
            by_difficulty[diff]["found_at_5"] += 1
        else:
            failures.append((case, metas[0].get("title", "") if metas else ""))

        if verbose:
            status = f"rank {first_hit}" if first_hit else "NOT FOUND"
            flag = "  [TRAP]" if case.get("trap") else ""
            safe_print(f"  [{status:>10}]  {case['note']}{flag}")
            if first_hit is None or first_hit > 5:
                got = (metas[0].get("title", "") if metas else "")[:58]
                safe_print(f"               top hit was: {got}")

    control_sims = []
    for case in controls:
        _, metas, _, top_sim = retriever.search(
            case["query"], top_k=max_k, candidates=candidates, **extra
        )
        control_sims.append((case["query"], top_sim,
                             metas[0].get("title", "") if metas else ""))

    total = len(scored)
    return {
        "recall": {k: recall_hits[k] / total for k in k_values},
        "mrr": sum(reciprocal_ranks) / total,
        "total": total,
        "by_difficulty": dict(by_difficulty),
        "failures": failures,
        "control_sims": control_sims,
        "avg_in_domain_sim": (sum(in_domain_sims) / len(in_domain_sims)
                              if in_domain_sims else 0.0),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate SEBI retrieval quality.")
    ap.add_argument("--no-rerank", action="store_true",
                    help="Evaluate without reranking, to measure its effect.")
    ap.add_argument("--no-bm25", action="store_true",
                    help="Evaluate without keyword search, to measure its effect.")
    ap.add_argument("--candidates", type=int, default=30,
                    help="Shortlist size fetched before reranking.")
    ap.add_argument("--current-only", action="store_true",
                    help="Leave out older versions of master circulars and regulations.")
    ap.add_argument("--verbose", action="store_true",
                    help="Show the rank found for each test query.")
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder
        import chromadb
    except ImportError as e:
        safe_print(f"Missing dependency: {e}")
        safe_print("Run:  pip install sentence-transformers chromadb rank_bm25")
        return

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        safe_print(f"No index found in ./{CHROMA_DIR}/. Run sebi_build_index.py first.")
        return

    built_with = (collection.metadata or {}).get("embed_model")
    if built_with and built_with != EMBED_MODEL:
        safe_print(f"Index built with '{built_with}' but config says '{EMBED_MODEL}'.")
        safe_print("Rebuild with:  python sebi_build_index.py --reset")
        return

    safe_print(f"Index holds {collection.count():,} chunks.")
    safe_print(f"Embedding model : {EMBED_MODEL}")
    embedder = SentenceTransformer(EMBED_MODEL)

    reranker = None
    if not args.no_rerank:
        safe_print(f"Reranker        : {RERANK_MODEL}")
        try:
            reranker = CrossEncoder(RERANK_MODEL)
        except Exception as e:
            safe_print(f"  couldn't load reranker ({e}); evaluating without it.")
    else:
        safe_print("Reranker        : disabled (--no-rerank)")

    bm25 = None
    if not args.no_bm25:
        safe_print("Keyword (BM25)  : enabled")
        try:
            bm25 = BM25Index.load_or_build()
        except Exception as e:
            safe_print(f"  couldn't build BM25 index ({e}); continuing without it.")
    else:
        safe_print("Keyword (BM25)  : disabled (--no-bm25)")

    retriever = HybridRetriever(collection, embedder, bm25=bm25, reranker=reranker)

    n_scored = len([q for q in TEST_QUERIES if not q.get("expect_no_answer")])
    safe_print(f"\nEvaluating {n_scored} scored queries "
               f"({len(TEST_QUERIES) - n_scored} out-of-domain controls) ...\n")

    older = None
    if args.current_only:
        from sebi_versions import superseded_ids
        older = superseded_ids()
        safe_print(f"Versions        : current only ({len(older):,} older documents hidden)")
        gone = [q.get("note") or q["query"] for q in TEST_QUERIES
                if any(cid.rsplit("_chunk", 1)[0] in older for cid in acceptable_ids(q))]
        if gone:
            safe_print(f"  {len(gone)} test question(s) are labelled with a chunk from an older "
                       f"version, so they cannot be answered:")
            for g in gone:
                safe_print(f"    - {g[:60]}")
    stats = evaluate(retriever, [1, 3, 5, 10], args.candidates, args.verbose, older,
                     current_only=args.current_only)

    safe_print(f"\n{'=' * 52}")
    safe_print("RETRIEVAL QUALITY   (scored on exact chunk id)")
    safe_print(f"{'=' * 52}")
    for k, v in stats["recall"].items():
        safe_print(f"  recall@{k:<3} {v:6.1%}  {'#' * int(v * 30)}")
    safe_print(f"  MRR       {stats['mrr']:6.3f}")
    safe_print(f"  ({stats['total']} scored queries)")

    safe_print(f"\n{'-' * 52}")
    safe_print("BY DIFFICULTY  (recall@5)")
    safe_print(f"{'-' * 52}")
    for diff in ("easy", "medium", "hard", "unspecified"):
        d = stats["by_difficulty"].get(diff)
        if not d:
            continue
        safe_print(f"  {diff:<12} {d['found_at_5'] / d['n']:6.1%}   "
                   f"({d['found_at_5']}/{d['n']})")

    if stats["failures"]:
        safe_print(f"\n{'-' * 52}")
        safe_print(f"MISSED  ({len(stats['failures'])} queries, not in top 5)")
        safe_print(f"{'-' * 52}")
        for case, got in stats["failures"]:
            safe_print(f"  - {case['note']}")
            safe_print(f"      asked   : {case['query'][:62]}")
            safe_print(f"      top hit : {got[:62]}")

    if stats["control_sims"]:
        safe_print(f"\n{'-' * 52}")
        safe_print("OUT-OF-DOMAIN CONTROLS")
        safe_print(f"{'-' * 52}")
        safe_print(f"  Average top similarity, real queries : "
                   f"{stats['avg_in_domain_sim']:.3f}")
        for q, sim, title in stats["control_sims"]:
            safe_print(f"  {sim:.3f}  {q[:40]}")
        safe_print("\n  The closer these are to the real-query average, the less")
        safe_print("  usable similarity is as a confidence signal downstream.")

    safe_print("\nrecall@5 is the number to watch: if the right clause isn't in")
    safe_print("the top 5, the model downstream cannot cite it correctly.")


if __name__ == "__main__":
    main()
