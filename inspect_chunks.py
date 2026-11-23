"""
inspect_chunks.py
=================
Look at how the chunks containing our failing answers are actually cut.

Three test queries now retrieve the RIGHT DOCUMENT but the WRONG CHUNK.
Before changing chunk size or overlap, this shows what those chunks
actually look like: where they start, where they end, and whether the
answer is split across a boundary. Guessing at parameters without
looking is how the earlier wrong turns happened.
"""

import json
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CHUNKS_FILE = "sebi_chunks.jsonl"

# Distinctive phrases from the answers that retrieval is missing.
TARGETS = [
    ("PIT trading window", "trading window shall be closed"),
    ("LODR related party", "annual consolidated turnover"),
    ("IA advertisement code", "advertisement code"),
    ("REIT ownership timing", "before allotment of units"),
    ("Investor Protection Fund", "Investor Protection Fund"),
    ("ICDR underwriter declaration", "adequacy of resources of"),
    ("ICDR application channels", "Bid cum Application Forms"),
    ("KYC verification", "verify the client"),
]


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def main():
    chunks = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    chunks.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["document_id"], []).append(c)
    for v in by_doc.values():
        v.sort(key=lambda c: c["chunk_index"])

    for label, phrase in TARGETS:
        print("=" * 72)
        print(f"{label}   —   looking for: {phrase!r}")
        print("=" * 72)

        hits = [c for c in chunks if norm(phrase) in norm(c["text"])]
        if not hits:
            print("  NOT PRESENT in any chunk — the answer was lost in extraction,")
            print("  or split across a boundary so no single chunk contains it.\n")
            continue

        print(f"  found in {len(hits)} chunk(s); showing the first\n")
        c = hits[0]
        siblings = by_doc.get(c["document_id"], [])
        print(f"  document : {c['title'][:66]}")
        print(f"  chunk    : #{c['chunk_index']} of {len(siblings)}")
        print(f"  length   : {len(c['text'])} chars")
        print()
        print("  --- how this chunk STARTS (first 150 chars) ---")
        print(f"  {c['text'][:150]!r}")
        print()
        print("  --- how this chunk ENDS (last 150 chars) ---")
        print(f"  {c['text'][-150:]!r}")

        # Does it begin mid-sentence? A lowercase or continuation start
        # means the preceding context is in another chunk entirely.
        first = c["text"].lstrip()[:1]
        if first and (first.islower() or first in ",;)"):
            print("\n  >> STARTS MID-SENTENCE: context is in the previous chunk.")
        print()


if __name__ == "__main__":
    main()
