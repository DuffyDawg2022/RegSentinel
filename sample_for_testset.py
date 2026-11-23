"""
sample_for_testset.py
=====================
Print real chunks, with their chunk_ids, so test queries can be written
against text that has actually been read.

WHY:
  Three earlier attempts at a test set were written from guesses about
  what the corpus contains. Each was wrong in a different way — phrases
  that spanned line breaks, phrases matching 114 different chunks,
  phrases that only appeared in repealed text. Tuning against those
  labels measured nothing.

  Ground truth has to run the other direction: read a specific chunk,
  write the question it answers, record THAT chunk's id. Then a hit
  means the system found the exact passage, not something adjacent.

WHAT IT SELECTS:
  Not a uniform random sample. Most chunks are unusable as test targets —
  form boilerplate, tables of contents, fragments, superseded text
  ("Prior to the substitution, the provision read as under"). This picks
  chunks that state a rule clearly enough that a question about them has
  one right answer:
    - long enough to contain a complete provision
    - starting at a sentence or clause boundary, not mid-word
    - containing obligation language (shall / must / required)
    - not marked as superseded
  and spreads the picks across categories so the set isn't all circulars.

  Chunks from an OLDER VERSION of a master circular or regulation are skipped
  unless --include-older is given, because search hides those documents and a
  question about one could never be answered.

USAGE:
    python sample_for_testset.py > candidates.txt
    python sample_for_testset.py --per-category 4 > candidates.txt
    python sample_for_testset.py --recovered --per-category 6 > recovered.txt
        only documents recovered after being overwritten (their ids end in
        "__" and eight letters or digits). A question whose answer lives only
        in one of these tests whether the recovery made the system better.
"""

import argparse
import json
import random
import re
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CHUNKS_FILE = "sebi_chunks.jsonl"
RECOVERED = re.compile(r"__[0-9a-f]{8}$")      # the code recover_overwritten.py adds

# Text that marks a chunk as unusable ground truth.
SUPERSEDED_MARKERS = [
    "prior to the substitution",
    "prior to substitution",
    "the provision read as under",
    "omitted by",
    "shall be omitted",
]

# Language indicating the chunk actually states an obligation, rather
# than being a heading, an address block, or a list of form fields.
OBLIGATION_MARKERS = [
    " shall ", " must ", " required to ", " shall not ",
    " is required ", " are required ", " may not ",
]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def is_usable(text: str) -> tuple[bool, str]:
    """Return (usable, reason_if_not)."""
    t = norm(text)

    # A complete obligation can be stated in fairly few words — the ITRI
    # half-yearly reporting rule is ~310 characters and perfectly
    # citable. The floor only needs to exclude headings and stubs.
    if len(t) < 250:
        return False, "too short to state a complete rule"
    low = t.lower()

    for m in SUPERSEDED_MARKERS:
        if m in low:
            return False, "contains superseded text"

    if not any(m in low for m in OBLIGATION_MARKERS):
        return False, "no obligation language (likely a heading or form)"

    # Starting lowercase or on punctuation means the sentence began in
    # the previous chunk, so this text can't stand alone as an answer.
    first = t[:1]
    if first.islower() or first in ",;)":
        return False, "starts mid-sentence"

    # Mostly-digits chunks are tables; mostly-uppercase are headers.
    digits = sum(c.isdigit() for c in t)
    if digits / max(len(t), 1) > 0.25:
        return False, "mostly numbers (likely a table)"

    # A URL-heavy chunk is usually a list of links, not a rule.
    if t.count("http") > 2:
        return False, "mostly links"

    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=3,
                    help="How many candidate chunks to show per category.")
    ap.add_argument("--chars", type=int, default=700,
                    help="How much of each chunk to print.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recovered", action="store_true",
                    help="Only documents recovered after being overwritten.")
    ap.add_argument("--include-older", action="store_true",
                    help="Also pick chunks from older versions of a master circular or regulation.")
    args = ap.parse_args()

    random.seed(args.seed)

    by_category = defaultdict(list)
    total = 0
    rejected = defaultdict(int)
    older = set()
    if not args.include_older:
        from sebi_versions import superseded_ids
        older = superseded_ids()

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            doc_id = r.get("document_id") or ""
            if args.recovered and not RECOVERED.search(doc_id):
                rejected["not a recovered document"] += 1
                continue
            if doc_id in older:
                rejected["an older version, hidden from search"] += 1
                continue
            ok, why = is_usable(r.get("text", ""))
            if ok:
                by_category[r.get("category", "?")].append(r)
            else:
                rejected[why] += 1

    usable = sum(len(v) for v in by_category.values())
    print(f"# {total:,} chunks scanned, {usable:,} usable as test targets")
    print("#")
    print("# rejected:")
    for why, n in sorted(rejected.items(), key=lambda kv: -kv[1]):
        print(f"#   {n:>7,}  {why}")
    print()

    for category in sorted(by_category):
        pool = by_category[category]
        picks = random.sample(pool, min(args.per_category, len(pool)))
        for r in picks:
            print("=" * 74)
            print(f"CHUNK_ID : {r['chunk_id']}")
            print(f"CATEGORY : {category}")
            print(f"TITLE    : {r.get('title', '')[:70]}")
            print(f"DATE     : {r.get('date', '')}")
            print("-" * 74)
            print(norm(r["text"])[:args.chars])
            print()


if __name__ == "__main__":
    main()
