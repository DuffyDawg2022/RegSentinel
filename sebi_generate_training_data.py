"""
sebi_generate_training_data.py
==============================
Build training pairs for fine-tuning the embedding model.

THE PROBLEM THIS SOLVES:
  Fine-tuning a retriever needs thousands of (question, correct passage)
  pairs. The project has twenty, hand-written for evaluation. Labelling
  thousands by hand is not feasible, and using the evaluation pairs for
  training would destroy the only honest measure of whether fine-tuning
  helped.

HOW THE PAIRS ARE MADE:
  The local LLM reads a regulation chunk and writes the question a
  compliance officer would ask that this chunk answers. That gives a
  (query, positive) pair per chunk, at whatever scale there is time for.
  The model generating the data is the same one already used for
  analysis, so nothing leaves the machine.

HARD NEGATIVES:
  A pair alone teaches little: the model must also learn what NOT to
  match. Random negatives are too easy — any chunk from an unrelated
  regulation is trivially distinguishable. So negatives are mined from
  the current index: retrieve the top results for the generated query
  and keep the high-ranking chunks that are NOT the source. Those are
  precisely the confusions the current model already makes.

EVALUATION LEAKAGE:
  Chunks named in sebi_testset.py are excluded outright. Training on
  them would inflate the measured improvement and make the whole
  exercise meaningless.

RESUMABLE:
  Pairs are appended one line at a time and already-processed chunk ids
  are skipped, matching the rest of the pipeline.

USAGE:
    python sebi_generate_training_data.py --count 3000
    python sebi_generate_training_data.py --count 3000 --resume
"""

import argparse
import json
import os
import random
import sys
import time

from sebi_config import CHROMA_DIR, CHUNKS_FILE, COLLECTION_NAME, EMBED_MODEL
from sebi_testset import TEST_QUERIES, acceptable_ids

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUT_FILE = "sebi_train_pairs.jsonl"
DEFAULT_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/generate"

# Asks for the question a practitioner would ask, in their own words.
# Echoing the chunk's phrasing back would train the model on lexical
# overlap, which is the one thing dense retrieval is meant to get past.
QUERY_PROMPT = """Below is a passage from SEBI regulation.

Write ONE question that a compliance officer would ask, which this \
passage answers.

Rules:
- Use everyday professional wording, NOT the passage's own phrasing.
- Ask about the obligation, deadline, threshold or prohibition it states.
- One sentence. No preamble, no quotation marks.
- If the passage states no rule (a heading, a form, a definition list, \
an address block), reply with exactly: SKIP

PASSAGE:
{text}

QUESTION:"""


def safe_print(*a):
    t = " ".join(str(x) for x in a)
    try:
        print(t, flush=True)
    except Exception:
        print(t.encode("ascii", "replace").decode("ascii"), flush=True)


def load_chunks(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def eval_chunk_ids():
    """Chunk ids used by the evaluation set, which must never be trained on."""
    ids = set()
    for case in TEST_QUERIES:
        ids |= acceptable_ids(case)
    return ids


def usable(chunk, min_chars=200):
    """Only chunks stating a rule make good training targets.

    The floor is lower than the 250 used when picking evaluation targets:
    a complete, citable obligation can run to about 210 characters, and
    for training more valid examples is worth more than a stricter bar.
    """
    t = " ".join((chunk.get("text") or "").split())
    if len(t) < min_chars:
        return False
    low = t.lower()
    if "prior to the substitution" in low or "prior to its substitution" in low:
        return False  # superseded text
    if not any(w in low for w in (" shall ", " must ", " required ",
                                  " prohibited ", " may not ")):
        return False
    if t[:1].islower():
        return False  # starts mid-sentence
    return True


def ask_model(prompt, model, timeout=90):
    import requests
    r = requests.post(OLLAMA_URL, json={
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0.7, "num_predict": 60},
    }, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "").strip()


def clean_query(raw):
    """Strip the wrappers models add around a one-line answer."""
    q = raw.strip().strip('"').strip()
    if not q or q.upper().startswith("SKIP"):
        return None
    q = q.split("\n")[0].strip().strip('"').strip()
    for prefix in ("Question:", "QUESTION:", "Q:"):
        if q.startswith(prefix):
            q = q[len(prefix):].strip()
    if len(q) < 15 or len(q) > 300:
        return None
    if not q.endswith("?"):
        # A statement is not a query; reject rather than patch it.
        return None
    return q


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["positive_id"])
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser(description="Generate embedding training pairs.")
    ap.add_argument("--count", type=int, default=2000,
                    help="How many chunks to generate a query for.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--negatives", type=int, default=3,
                    help="Hard negatives mined per pair.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-negatives", action="store_true",
                    help="Skip negative mining (faster, weaker training data).")
    args = ap.parse_args()

    if not os.path.exists(CHUNKS_FILE):
        safe_print(f"Missing {CHUNKS_FILE}. Run sebi_extract_text.py first.")
        return

    chunks = load_chunks(CHUNKS_FILE)
    by_id = {c["chunk_id"]: c for c in chunks}
    held_out = eval_chunk_ids()
    safe_print(f"{len(chunks):,} chunks loaded")
    safe_print(f"{len(held_out)} evaluation chunks held out of training")

    candidates = [c for c in chunks
                  if c["chunk_id"] not in held_out and usable(c)]
    safe_print(f"{len(candidates):,} chunks state a rule and can be used")

    random.seed(args.seed)
    random.shuffle(candidates)

    done = load_done(OUT_FILE)
    if done:
        safe_print(f"{len(done):,} pairs already generated; resuming")
    todo = [c for c in candidates if c["chunk_id"] not in done][:args.count]
    if not todo:
        safe_print("Nothing to do.")
        return

    # Retriever, used only for mining hard negatives.
    retriever = None
    if not args.no_negatives:
        try:
            from sentence_transformers import SentenceTransformer
            import chromadb
            from sebi_retriever import HybridRetriever
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            collection = client.get_collection(COLLECTION_NAME)
            embedder = SentenceTransformer(EMBED_MODEL)
            retriever = HybridRetriever(collection, embedder)
            safe_print("hard-negative mining enabled")
        except Exception as e:
            safe_print(f"  could not load retriever ({e}); continuing without "
                       f"hard negatives")

    safe_print(f"\nGenerating {len(todo):,} pairs with {args.model} ...\n")
    started = time.time()
    written = skipped = failed = 0

    with open(OUT_FILE, "a", encoding="utf-8") as out:
        for i, chunk in enumerate(todo, 1):
            try:
                raw = ask_model(QUERY_PROMPT.format(text=chunk["text"][:1800]),
                                args.model)
            except Exception as e:
                failed += 1
                safe_print(f"  [{i}/{len(todo)}] model error: {e}")
                continue

            query = clean_query(raw)
            if query is None:
                skipped += 1
                continue

            record = {
                "query": query,
                "positive_id": chunk["chunk_id"],
                "positive": chunk["text"],
                "positive_title": chunk.get("title", ""),
                "negatives": [],
            }

            if retriever is not None:
                try:
                    _d, _m, ids, _s = retriever.search(
                        query, top_k=args.negatives + 3, candidates=20)
                    negs = [i2 for i2 in ids
                            if i2 != chunk["chunk_id"] and i2 in by_id]
                    record["negatives"] = [
                        by_id[n]["text"] for n in negs[:args.negatives]]
                except Exception:
                    pass

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            written += 1

            if i % 25 == 0:
                rate = (time.time() - started) / i
                left = rate * (len(todo) - i) / 60
                safe_print(f"  [{i}/{len(todo)}]  {written} written, "
                           f"{skipped} skipped  ·  ~{left:.0f} min left")

    mins = (time.time() - started) / 60
    safe_print(f"\nDone in {mins:.1f} min.")
    safe_print(f"  written : {written:,}")
    safe_print(f"  skipped : {skipped:,}  (model judged the chunk stateless)")
    safe_print(f"  failed  : {failed:,}")
    safe_print(f"\nPairs saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
