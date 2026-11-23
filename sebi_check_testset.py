"""
sebi_check_testset.py
=====================
Verify that every evaluation query is actually answerable.

WHY THIS EXISTS:
  A test set can be wrong in a way that looks exactly like the system
  being wrong. Three phrases in an earlier version of sebi_testset.py
  matched zero chunks, so those queries could never pass no matter how
  good retrieval was — and the resulting scores were read as retrieval
  failures for some time before anyone checked.

  Two distinct causes, both worth catching:

  1. THE PHRASE ISN'T IN THE CORPUS AT ALL. The test is unwinnable and
     the phrase needs correcting, or the query dropped.

  2. THE PHRASE IS THERE BUT ONLY MATCHES WITH WHITESPACE NORMALISED.
     PDF text keeps its original line breaks, so a clause stored as
     "exceeds ten percent of\\nthe annual consolidated turnover" fails a
     plain substring test against the same words written with spaces.
     This one is a bug in the matcher, not the test set — and it is the
     kind that silently understates quality everywhere.

  Run this whenever you add or edit test queries.

USAGE:
    python sebi_check_testset.py
"""

import json
import re
import sys

from sebi_config import CHUNKS_FILE
from sebi_testset import TEST_QUERIES

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"))


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def main():
    safe_print(f"Loading {CHUNKS_FILE} ...")
    raw, norm = [], []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            combined = f"{r.get('title', '')} {r.get('text', '')}"
            raw.append(combined.lower())
            norm.append(normalise(combined))
    safe_print(f"Loaded {len(raw):,} chunks.\n")

    scored = [q for q in TEST_QUERIES if not q.get("expect_no_answer")]

    unwinnable, whitespace_only, ok = [], [], 0

    for case in scored:
        phrases = case["must_contain_any"]
        raw_hits = sum(1 for h in raw if any(p.lower() in h for p in phrases))
        norm_hits = sum(1 for h in norm if any(normalise(p) in h for p in phrases))

        if norm_hits == 0:
            unwinnable.append((case, phrases))
        elif raw_hits == 0:
            whitespace_only.append((case, norm_hits))
        else:
            ok += 1

    safe_print(f"{'=' * 58}")
    safe_print("TEST SET VALIDITY")
    safe_print(f"{'=' * 58}")
    safe_print(f"  answerable            {ok}/{len(scored)}")
    safe_print(f"  whitespace-only match {len(whitespace_only)}")
    safe_print(f"  unwinnable            {len(unwinnable)}")

    if whitespace_only:
        safe_print(f"\n{'-' * 58}")
        safe_print("MATCH ONLY AFTER WHITESPACE NORMALISATION")
        safe_print(f"{'-' * 58}")
        safe_print("These are fine — but only because the evaluator normalises")
        safe_print("whitespace. Without that they would score as failures.\n")
        for case, n in whitespace_only:
            safe_print(f"  {n:>4} chunks   {case['note']}")

    if unwinnable:
        safe_print(f"\n{'-' * 58}")
        safe_print("UNWINNABLE — no chunk contains any required phrase")
        safe_print(f"{'-' * 58}")
        safe_print("Fix the phrases or drop the query; leaving them in makes")
        safe_print("retrieval look worse than it is.\n")
        for case, phrases in unwinnable:
            safe_print(f"  - {case['note']}")
            safe_print(f"      query    : {case['query'][:60]}")
            for p in phrases:
                safe_print(f"      missing  : {p[:60]}")

    if not unwinnable:
        safe_print("\nEvery scored query is answerable from the corpus.")


if __name__ == "__main__":
    main()
