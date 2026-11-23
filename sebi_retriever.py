"""
sebi_retriever.py
=================
Hybrid retrieval: keyword search and vector search combined, then
reranked.

WHY HYBRID:
  The measured failures of pure vector search were mostly EXACT NAMES.
  Queries for "Investor Protection Fund", "advertisement code", and "net
  worth" all missed, even though those exact phrases sit in the corpus.
  Embeddings compress text into a general sense of meaning, which is what
  lets them match "inform the exchange within two days" to "disclosure
  within 24 hours" — but it also blurs precise, defined terms together.
  Keyword search (BM25) has the opposite profile: excellent at exact
  terms, useless at paraphrase.

  Running both and merging their rankings covers each one's blind spot.

HOW THE MERGE WORKS (Reciprocal Rank Fusion):
  BM25 scores and vector distances aren't comparable — different scales,
  different distributions — so averaging them is meaningless. RRF ignores
  the scores and uses only the RANKS: each document scores
  sum(1 / (k + rank)) over the lists it appears in. A document ranked
  highly by either method rises; one ranked highly by both rises further.
  It needs no tuning and no score normalisation.

THREE STAGES:
  1. BM25 over all chunks           -> keyword candidates
  2. Vector search over all chunks  -> semantic candidates
  3. RRF merge, then cross-encoder rerank of the merged shortlist

THE BM25 INDEX:
  Built once from sebi_chunks.jsonl and cached to disk, because
  tokenising 36,000 chunks takes ~30 seconds and doing that per query
  would make search unusable.
"""

import json
import os
import pickle
import re

import sebi_offline  # noqa: F401  (sets the offline switches before any model library loads)
from sebi_config import CHUNKS_FILE, format_query

BM25_CACHE = "bm25_index.pkl"

# RRF constant. 60 is the value from the original paper and the usual
# default; it damps the influence of very high ranks so one method can't
# dominate the merge outright.
RRF_K = 60


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text, flush=True)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens.

    Legal citations like "Regulation 24(i)(f)" and "SEBI/HO/MRD/2023/7"
    matter here, so digits are kept and splitting is on non-alphanumerics
    rather than whitespace, which would leave punctuation glued to words.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Keyword search over the chunk corpus."""

    def __init__(self, chunk_ids: list[str], bm25):
        self.chunk_ids = chunk_ids
        self.bm25 = bm25

    @classmethod
    def build(cls, chunks_file: str = CHUNKS_FILE):
        from rank_bm25 import BM25Okapi

        chunk_ids, corpus = [], []
        with open(chunks_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Index title + category alongside the text, so a query
                # naming a regulation matches even when the chunk body
                # never repeats that name.
                title = r.get("title", "") or ""
                category = r.get("category", "") or ""
                chunk_ids.append(r["chunk_id"])
                corpus.append(tokenize(f"{category} {title} {r.get('text', '')}"))

        return cls(chunk_ids, BM25Okapi(corpus))

    def save(self, path: str = BM25_CACHE):
        with open(path, "wb") as f:
            pickle.dump({"chunk_ids": self.chunk_ids, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: str = BM25_CACHE):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["chunk_ids"], d["bm25"])

    @classmethod
    def load_or_build(cls, chunks_file: str = CHUNKS_FILE,
                      path: str = BM25_CACHE, quiet: bool = False):
        if os.path.exists(path):
            try:
                return cls.load(path)
            except Exception as e:
                if not quiet:
                    safe_print(f"  BM25 cache unreadable ({e}); rebuilding.")
        if not quiet:
            safe_print("  Building BM25 keyword index (one-time, ~30s) ...")
        idx = cls.build(chunks_file)
        idx.save(path)
        if not quiet:
            safe_print(f"  BM25 index cached to {path}")
        return idx

    def search(self, query: str, top_n: int) -> list[str]:
        """Chunk_ids ranked by keyword relevance, best first."""
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # Drop zero-score hits: with no term overlap at all BM25's
        # ordering is arbitrary and would only add noise to the merge.
        return [self.chunk_ids[i] for i in ranked[:top_n] if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Merge several ranked id lists into one. See module docstring."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: scores[d], reverse=True)


class HybridRetriever:
    """Keyword + vector retrieval, optionally reranked."""

    def __init__(self, collection, embedder, bm25=None, reranker=None):
        self.collection = collection
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker

    def _vector_ids(self, query: str, n: int, category: str | None):
        q_emb = self.embedder.encode(
            [format_query(query)], convert_to_numpy=True, normalize_embeddings=True
        ).tolist()
        res = self.collection.query(
            query_embeddings=q_emb,
            n_results=n,
            where={"category": category} if category else None,
        )
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        top_sim = (1 - dists[0]) if dists else 0.0
        return ids, top_sim

    def _fetch(self, ids: list[str]):
        """Documents, metadata and ids for a list of chunk_ids, in the
        order given (Chroma returns its own order, so we remap)."""
        if not ids:
            return [], [], []
        got = self.collection.get(ids=ids, include=["documents", "metadatas"])
        by_id = {
            i: (d, m)
            for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])
        }
        docs, metas, kept = [], [], []
        for i in ids:
            if i in by_id:
                d, m = by_id[i]
                docs.append(d)
                metas.append(m)
                kept.append(i)
        return docs, metas, kept

    def search(self, query: str, top_k: int = 5, candidates: int = 30,
               category: str | None = None,
               exclude_titles: list[str] | None = None,
               exclude_docs=None, demote_historical: bool = False,
               context: str = "", context_in_rerank: bool = False):
        """Return (docs, metas, ids, top_vector_similarity).

        context: a line or two from the document the clause came from (its title
        and opening sentence). A clause such as "The tendering period shall
        remain open for fifteen working days" never says "open offer", so on its
        own it can pull passages from the wrong regulation. The context is added
        to the query that GATHERS candidates; the reranker still scores the
        clause alone unless context_in_rerank is set. Empty means no change.

        The ids are returned so evaluation can check whether the exact
        expected chunk was retrieved, rather than inferring correctness
        from phrase matching — which proved unreliable.

        exclude_docs: document ids to leave out, used to hide older versions
        of a master circular or regulation (see sebi_versions.py).

        demote_historical: passages that open with a note on what a provision
        used to say ("Prior to the substitution, ...") go to the bottom of the
        results. They are demoted, not removed, because such a chunk can go on
        to carry current text.

        An exclude_titles entry that starts with "text:" is matched against the
        passage itself, not the title. That is how the listed-company scope
        skips not-for-profit and social stock exchange passages, which sit
        inside the Listing Obligations Regulations.

        exclude_titles: words; any regulation whose title contains one is
        skipped (see sebi_scopes.py). The pool is widened threefold first,
        because on a clause about a provision SEBI repeats for every kind of
        entity, most of the top results can be near-copies from regulations
        that are then removed, and the shortlist would run dry.
        """
        words = [w.lower() for w in (exclude_titles or []) if w]
        exclusions = [w for w in words if not w.startswith("text:")]
        text_words = [w[5:] for w in words if w.startswith("text:") and w[5:]]
        skip_docs = set(exclude_docs or ())
        filtering = bool(exclusions or text_words or skip_docs)
        pool = candidates * 3 if (filtering or demote_historical) else candidates

        gather_query = f"{context.strip()}\n{query}" if context and context.strip() else query
        vec_ids, top_sim = self._vector_ids(gather_query, pool, category)

        rankings = [vec_ids]
        if self.bm25 is not None:
            kw_ids = self.bm25.search(gather_query, pool)
            if category:
                # BM25 has no metadata filter of its own. Restrict to ids
                # the vector side already returned for this category; if
                # that empties the list, keep the unfiltered one rather
                # than losing the keyword signal entirely.
                allowed = set(vec_ids)
                kw_ids = [i for i in kw_ids if i in allowed] or kw_ids
            rankings.append(kw_ids)

        merged_ids = reciprocal_rank_fusion(rankings)[:pool]
        docs, metas, ids = self._fetch(merged_ids)

        if filtering:
            keep = [i for i, m in enumerate(metas)
                    if not any(w in (m.get("title") or "").lower()
                               for w in exclusions)
                    and (m.get("document_id") not in skip_docs)
                    and not any(w in docs[i].lower() for w in text_words)]
            docs = [docs[i] for i in keep][:candidates]
            metas = [metas[i] for i in keep][:candidates]
            ids = [ids[i] for i in keep][:candidates]

        self.last_scores = []             # the reranker's score for each passage returned
        if not docs:
            return [], [], [], top_sim

        def demoted(order):
            """Same order, but passages about the past go last."""
            if not demote_historical:
                return order
            from sebi_versions import is_historical
            now = [i for i in order if not is_historical(docs[i])]
            return now + [i for i in order if is_historical(docs[i])]

        if self.reranker is None:
            order = demoted(list(range(len(docs))))[:top_k]
            return [docs[i] for i in order], [metas[i] for i in order], [ids[i] for i in order], top_sim

        pairs = []
        for d, m in zip(docs, metas):
            header = " | ".join(
                p for p in (m.get("category", ""), m.get("title", "")) if p
            )
            pairs.append((gather_query if context_in_rerank else query,
                          f"{header}\n\n{d}" if header else d))

        scores = self.reranker.predict(pairs)
        order = demoted(sorted(range(len(docs)), key=lambda i: scores[i], reverse=True))
        # Kept for calibration (record_retrieval.py): how relevant did the reranker
        # think each passage was? The return value is unchanged.
        self.last_scores = [float(scores[i]) for i in order[:top_k]]
        return (
            [docs[i] for i in order[:top_k]],
            [metas[i] for i in order[:top_k]],
            [ids[i] for i in order[:top_k]],
            top_sim,
        )
