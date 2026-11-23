"""
sebi_config.py
==============
Settings shared by the indexing, search, and evaluation scripts.

Keeping these in one place matters more than it looks. If the index is
built with one embedding model and searched with another, every query
silently returns nonsense — the vectors aren't comparable, but nothing
errors out. Same for the query prefix below. One definition, imported
everywhere, removes that whole class of bug.
"""

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "sebi_regulations"
CHUNKS_FILE = "sebi_chunks.jsonl"

# Embedding model. BGE-base is stronger than MiniLM on retrieval,
# particularly for dense legal prose where the correct clause shares few
# words with the query.
#   BAAI/bge-base-en-v1.5   768-dim, ~440MB  (default)
#   BAAI/bge-small-en-v1.5  384-dim, ~130MB  (lighter, still good)
#   all-MiniLM-L6-v2        384-dim, ~90MB   (original, weakest)
EMBED_MODEL = "models/bge-sebi/final"

# Cross-encoder used to rerank the shortlist. It reads the query and the
# passage together rather than comparing two independent vectors, which
# is why it catches cases where a passage merely repeats the query's
# words without being about the same thing.
RERANK_MODEL = "BAAI/bge-reranker-base"

# BGE models were trained with this instruction prefixed to QUERIES only
# (never to documents). Omitting it measurably degrades retrieval, and
# adding it to documents also degrades it — so it belongs in exactly one
# place, applied in exactly one direction.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def is_bge(model_name: str) -> bool:
    return "bge" in model_name.lower()


def format_query(query: str, model_name: str = EMBED_MODEL) -> str:
    """Apply the query-side instruction prefix when the model expects it."""
    return f"{QUERY_PREFIX}{query}" if is_bge(model_name) else query


def format_document(record: dict) -> str:
    """Build the text that gets embedded for a chunk.

    The chunk's own words are often not enough to identify what law it
    belongs to. A clause reading "the trading window shall be closed
    when the compliance officer determines..." says nothing about insider
    trading, so a query on that topic can rank it below an unrelated
    circular that happens to repeat "trading" and "closure". Prepending
    the category and document title puts that context into the chunk's
    own embedding.

    No prefix is added for BGE here: the instruction above is query-side
    only.
    """
    title = (record.get("title") or "").strip()
    category = (record.get("category") or "").strip()
    text = (record.get("text") or "").strip()

    header = " | ".join(p for p in (category, title) if p)
    return f"{header}\n\n{text}" if header else text
