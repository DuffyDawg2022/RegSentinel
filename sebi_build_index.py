"""
sebi_build_index.py
===================
Step 2 of RegSentinel: turn the extracted text chunks into a searchable
index.

WHAT THIS DOES:
  1. Reads sebi_chunks.jsonl (produced by sebi_extract_text.py).
  2. Runs each chunk through an embedding model, which converts text into
     a list of numbers capturing its meaning. Two passages about the same
     rule end up with similar numbers even when they share no words.
  3. Stores those vectors, plus each chunk's text and metadata, in Chroma
     — a local database built for finding nearest vectors quickly.

WHY VECTOR SEARCH:
  Keyword search fails on legal text. A filing might say "the company
  will inform the exchange within two days"; the governing rule says
  "disclosure to the stock exchange shall be made within 24 hours". No
  shared keywords, same subject.

WHAT GETS EMBEDDED vs STORED:
  The embedded text includes the document title and category (see
  sebi_config.format_document) so each chunk carries its own context.
  The stored document is the plain regulation text — that is what gets
  shown to the user and passed to the model later.

RESUMABILITY:
  Chroma persists as it goes and the script skips chunk_ids already
  present, so an interrupted run continues instead of restarting.

FIRST RUN NEEDS INTERNET:
  The embedding model downloads once and is cached locally. Every run
  after that is fully offline, per the design doc's "fully functional
  after first-run setup".

USAGE:
    pip install sentence-transformers chromadb
    python sebi_build_index.py                 # build (or resume)
    python sebi_build_index.py --reset         # rebuild from scratch
"""

import argparse
import json
import os
import sys

from sebi_config import (
    CHROMA_DIR, CHUNKS_FILE, COLLECTION_NAME, EMBED_MODEL, format_document,
)

# SEBI text contains typographic characters Windows' console can't print.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BATCH_SIZE = 512


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text, flush=True)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


def load_chunks(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                safe_print(f"  skipping malformed line {line_no}: {e}")
    return records


def chunk_metadata(r: dict) -> dict:
    """Chroma metadata must be flat scalars, and None is rejected."""
    return {
        "document_id": str(r.get("document_id", "")),
        "chunk_index": int(r.get("chunk_index", 0)),
        "category": str(r.get("category", "")),
        "title": str(r.get("title", "")),
        "date": str(r.get("date", "")),
        "circular_no": str(r.get("circular_no", "")),
        "source_url": str(r.get("source_url", "")),
    }


def main():
    ap = argparse.ArgumentParser(description="Build the SEBI regulation vector index.")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                    help="Chunks per batch. Lower this if you run out of memory.")
    ap.add_argument("--device", default=None,
                    help="'cuda' for GPU, 'cpu' to force CPU. Default: auto-detect.")
    ap.add_argument("--reset", action="store_true",
                    help="Delete the existing index and rebuild from scratch.")
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
        import chromadb
    except ImportError as e:
        safe_print(f"Missing dependency: {e}")
        safe_print("Run:  pip install sentence-transformers chromadb")
        return

    if not os.path.exists(CHUNKS_FILE):
        safe_print(f"Can't find {CHUNKS_FILE}. Run sebi_extract_text.py first.")
        return

    safe_print(f"Loading chunks from {CHUNKS_FILE} ...")
    records = load_chunks(CHUNKS_FILE)
    safe_print(f"Loaded {len(records):,} chunks.")
    if not records:
        return

    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    safe_print(f"Loading embedding model '{EMBED_MODEL}' on {device} ...")
    safe_print("(First run downloads the model; later runs work offline.)")
    try:
        model = SentenceTransformer(EMBED_MODEL, device=device)
    except Exception as e:
        safe_print("\nCouldn't load the embedding model.")
        safe_print(f"Reason: {e}\n")
        safe_print("Most likely causes:")
        safe_print("  - No internet connection (the model downloads once on first run)")
        safe_print("  - A firewall or proxy blocking huggingface.co")
        safe_print("\nOnce downloaded successfully it is cached, and later runs")
        safe_print("work fully offline.")
        return

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if args.reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            safe_print("Deleted existing collection (--reset).")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        # Cosine suits normalised sentence embeddings better than
        # Chroma's default squared-L2.
        metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
    )

    # Guard against the silent-failure case: an index built with one model
    # and queried with another returns plausible-looking nonsense with no
    # error anywhere.
    existing_model = (collection.metadata or {}).get("embed_model")
    if existing_model and existing_model != EMBED_MODEL and not args.reset:
        safe_print(f"\nThis index was built with '{existing_model}',")
        safe_print(f"but the current setting is '{EMBED_MODEL}'.")
        safe_print("Mixing models makes every search silently wrong.")
        safe_print("\nRebuild with:  python sebi_build_index.py --reset")
        return

    existing_ids: set[str] = set()
    try:
        already = collection.count()
        if already:
            safe_print(f"Collection already holds {already:,} chunks; checking which...")
            offset = 0
            while offset < already:
                got = collection.get(limit=10000, offset=offset, include=[])
                ids = got.get("ids", [])
                if not ids:
                    break
                existing_ids.update(ids)
                offset += len(ids)
    except Exception as e:
        safe_print(f"  couldn't read existing ids ({e}); proceeding without skip list.")

    todo = [r for r in records if r["chunk_id"] not in existing_ids]
    safe_print(f"{len(todo):,} chunks to index ({len(records) - len(todo):,} already done).\n")
    if not todo:
        safe_print("Index is already up to date.")
        return

    total = len(todo)
    done = 0
    for start in range(0, total, args.batch_size):
        batch = todo[start:start + args.batch_size]

        embeddings = model.encode(
            [format_document(r) for r in batch],
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        collection.add(
            ids=[r["chunk_id"] for r in batch],
            embeddings=embeddings,
            documents=[r["text"] for r in batch],
            metadatas=[chunk_metadata(r) for r in batch],
        )

        done += len(batch)
        safe_print(f"  indexed {done:,}/{total:,} ({done / total * 100:.1f}%)")

    safe_print(f"\nDone. Index holds {collection.count():,} chunks in ./{CHROMA_DIR}/")


if __name__ == "__main__":
    main()
