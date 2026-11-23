"""
sebi_search.py
==============
Search the SEBI regulation index.

This is the design doc's "standalone regulation search, independent of
any uploaded document" (§1), and the tool for inspecting retrieval
quality by hand alongside the numbers from sebi_eval_retrieval.py.

It uses the same HybridRetriever the evaluation does, deliberately: if
search and evaluation used different code, the measured numbers would
stop describing what users actually experience.

RETRIEVAL PIPELINE (see sebi_retriever.py for the reasoning):
  keyword search + vector search -> merged by rank -> reranked

USAGE:
    python sebi_search.py "disclosure timeline for InvITs"
    python sebi_search.py "insider trading window" --top-k 10
    python sebi_search.py "KYC requirements" --category regulations
    python sebi_search.py "net worth" --no-bm25      # compare
    python sebi_search.py                            # interactive
"""

import argparse
import sys
import textwrap

from sebi_config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, RERANK_MODEL
from sebi_retriever import BM25Index, HybridRetriever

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


def show_result(rank: int, doc: str, meta: dict):
    safe_print(f"\n{'=' * 70}")
    safe_print(f"#{rank}")
    safe_print(f"{'=' * 70}")
    safe_print(f"Title    : {(meta.get('title') or '')[:100]}")
    safe_print(f"Category : {meta.get('category', '')}")
    safe_print(f"Date     : {meta.get('date', '')}")
    if meta.get("circular_no"):
        safe_print(f"Circular : {meta['circular_no']}")
    if meta.get("source_url"):
        safe_print(f"Source   : {meta['source_url'][:100]}")
    safe_print("")
    for line in textwrap.wrap(doc, width=70)[:12]:
        safe_print(f"  {line}")


def run_query(retriever, query, top_k, category, candidates, exclude_docs=None,
              current_only=False):
    extra = {}
    if exclude_docs:
        extra["exclude_docs"] = exclude_docs
    if current_only:
        extra["demote_historical"] = True
    docs, metas, _ids, top_sim = retriever.search(
        query, top_k=top_k, candidates=candidates, category=category, **extra
    )
    if not docs:
        safe_print("No results found.")
        return

    safe_print(f"\nTop {len(docs)} results for {query!r}")
    # Shown as a rough sanity indicator only. Measured against
    # out-of-domain controls, similarity separates nonsense queries from
    # real ones only weakly — it is not a confidence score.
    safe_print(f"(best vector similarity {top_sim:.3f})")
    for i, (doc, meta) in enumerate(zip(docs, metas), 1):
        show_result(i, doc, meta)


def main():
    ap = argparse.ArgumentParser(description="Search the SEBI regulation index.")
    ap.add_argument("query", nargs="*", help="What to search for.")
    ap.add_argument("--top-k", type=int, default=5, help="Results to show.")
    ap.add_argument("--candidates", type=int, default=30,
                    help="Shortlist size before reranking.")
    ap.add_argument("--category", default=None,
                    help="Restrict to one category, e.g. regulations, circulars.")
    ap.add_argument("--all-versions", action="store_true",
                    help="Also search older versions of master circulars and regulations.")
    ap.add_argument("--no-rerank", action="store_true", help="Skip reranking.")
    ap.add_argument("--no-bm25", action="store_true", help="Skip keyword search.")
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
        safe_print(f"This index was built with '{built_with}' but the current")
        safe_print(f"setting is '{EMBED_MODEL}'. Searches would be meaningless.")
        safe_print("Rebuild with:  python sebi_build_index.py --reset")
        return

    safe_print(f"Index holds {collection.count():,} chunks.")
    safe_print(f"Loading embedding model '{EMBED_MODEL}' ...")
    embedder = SentenceTransformer(EMBED_MODEL)

    reranker = None
    if not args.no_rerank:
        try:
            reranker = CrossEncoder(RERANK_MODEL)
        except Exception as e:
            safe_print(f"  couldn't load reranker ({e}); continuing without it.")

    bm25 = None
    if not args.no_bm25:
        try:
            bm25 = BM25Index.load_or_build()
        except Exception as e:
            safe_print(f"  couldn't build BM25 index ({e}); continuing without it.")

    retriever = HybridRetriever(collection, embedder, bm25=bm25, reranker=reranker)

    older = None
    current = not args.all_versions
    if current:
        from sebi_versions import superseded_ids
        older = superseded_ids() or None
        safe_print(f"Searching current versions only ({len(older or ()):,} older documents "
                   f"hidden; add --all-versions to include them).")

    if args.query:
        run_query(retriever, " ".join(args.query), args.top_k,
                  args.category, args.candidates, older, current)
        return

    safe_print("\nEnter a search (blank line or Ctrl+C to quit).")
    while True:
        try:
            q = input("\nsearch> ").strip()
        except (EOFError, KeyboardInterrupt):
            safe_print("")
            break
        if not q:
            break
        run_query(retriever, q, args.top_k, args.category, args.candidates, older, current)


if __name__ == "__main__":
    main()
