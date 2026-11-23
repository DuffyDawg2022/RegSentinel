"""
explain_misses.py
=================
Why did a test question get worse after documents were added?

The test set labels one exact chunk as correct. Add a second version of the
same circular and the search can return the right TEXT from the new document
while the labelled chunk comes second, and the score counts that as a miss
even though a reader would be satisfied. Or the new documents may genuinely
crowd the right passage out. This script tells the two apart.

For each question it shows the labelled passage, then the top ten results,
and marks each result:
    LABELLED     the exact chunk the test set expects
    same text    a copy of it (at least 90% the same) from another document
    contains it  a longer chunk that includes most of its wording, such as a
                 master circular that restates an older circular's rule
    near copy    a close version (60 to 90% the same)
    different    a different passage
The "has its text" column is the share of the labelled passage's wording found
in each result.

USAGE (inside the sebi_scraper folder; with the GPU hidden if it crashes)
    python explain_misses.py 2 3 4         # question numbers from compare_runs
    python explain_misses.py --duplicates  # how much of the corpus repeats
    python explain_misses.py --versions    # older versions of master circulars
    python explain_misses.py --historical  # chunks that are footnotes about the past
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from sebi_testset import TEST_QUERIES, acceptable_ids

CHUNKS_FILE = "sebi_chunks.jsonl"
SAME, NEAR, CONTAINS = 0.90, 0.60, 0.60


def say(*a):
    print(*a, flush=True)


def normalise(text):
    return " ".join((text or "").lower().split())


def shingles(text, n=5):
    words = normalise(text).split()
    if len(words) <= n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def similarity(a, b):
    """Share of 5-word phrases the two passages have in common."""
    sa, sb = shingles(a), shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def containment(passage, result):
    """Share of the labelled passage's 5-word phrases that appear in the result.
    High when a longer chunk (a master circular that restates the rule, say)
    includes the passage, even though the two chunks are not alike overall."""
    sp, sr = shingles(passage), shingles(result)
    if len(sp) < 8 or not sr:
        return 0.0
    return len(sp & sr) / len(sp)


def doc_of(chunk_id):
    return chunk_id.rsplit("_chunk", 1)[0]


def find_chunks(wanted):
    """The labelled chunks' records, read from the chunk file."""
    found = {}
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("chunk_id") in wanted:
                found[r["chunk_id"]] = r
                if len(found) == len(wanted):
                    break
    return found


def explain(number, retriever, top_k=10):
    case = TEST_QUERIES[number - 1]
    want = acceptable_ids(case)
    say("=" * 76)
    say(f"Question {number}: {case.get('note') or case['query']}")
    say(f"  asked: {case['query']}")
    labelled = find_chunks(want)
    if not labelled:
        say("  The labelled chunk is not in the chunk file, so it cannot be compared.")
        return
    ref = next(iter(labelled.values()))
    say(f"  labelled passage: {ref['chunk_id']}")
    say(f"      {' '.join(ref['text'].split())[:150]}")

    docs, metas, ids, _sim = retriever.search(case["query"], top_k=top_k, candidates=30)
    say("")
    say(f"  {'rank':<5}{'what it is':<13}{'has its text':<14}{'document':<54}")
    kinds = []
    for rank, (doc, meta, cid) in enumerate(zip(docs, metas, ids), 1):
        jac = max(similarity(doc, r["text"]) for r in labelled.values())
        have = max(containment(r["text"], doc) for r in labelled.values())
        if cid in want:
            kind = "LABELLED"
        elif jac >= SAME:
            kind = "same text"
        elif have >= CONTAINS:
            kind = "contains it"
        elif jac >= NEAR:
            kind = "near copy"
        else:
            kind = "different"
        kinds.append(kind)
        title = " ".join(((meta or {}).get("title") or "").split())[:34]
        say(f"  {rank:<5}{kind:<13}{have:>5.0%}         {doc_of(cid)[:30]:<31}{title}")

    pos = kinds.index("LABELLED") + 1 if "LABELLED" in kinds else None
    ahead = kinds[:pos - 1] if pos else kinds
    carry = sum(k in ("same text", "contains it", "near copy") for k in ahead)
    say("")
    if pos is None:
        say(f"  The labelled passage is not in the top {top_k}.")
    else:
        say(f"  The labelled passage is at rank {pos}.")
    where = "ahead of it" if pos else "in the top results"
    if carry:
        say(f"  {carry} of the {len(ahead)} results {where} carry its wording (copies, or longer")
        say("  passages that include it), so the right TEXT was found; the test set")
        say("  labels only one chunk.")
        if carry < len(ahead):
            say(f"  The other {len(ahead) - carry} are different passages.")
    elif ahead:
        say(f"  The {len(ahead)} results {where} are different passages: a real miss.")


def duplicates_report():
    seen = defaultdict(set)          # normalised text -> the documents that hold it
    first = {}
    n = 0
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            n += 1
            key = normalise(r.get("text"))
            if len(key) < 120:
                continue             # headings and fragments repeat harmlessly
            seen[key].add(r.get("document_id"))
            first.setdefault(key, (r.get("title") or "", r.get("document_id")))
    groups = {k: d for k, d in seen.items() if len(d) > 1}
    in_groups = 0
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                key = normalise(json.loads(line).get("text"))
            except ValueError:
                continue
            if key in groups:
                in_groups += 1
    say(f"{n:,} chunks in the corpus.")
    say(f"{in_groups:,} ({100 * in_groups / n:.0f}%) have an identical twin in another document.")
    say(f"{len(groups):,} distinct passages are repeated across documents.")
    size = Counter(len(d) for d in groups.values())
    say("Copies per repeated passage:  " + ",  ".join(f"{k} copies: {v:,}" for k, v in sorted(size.items())[:6]))
    pairs = Counter()
    for docs in groups.values():
        ds = sorted(docs)
        for i in range(len(ds)):
            for j in range(i + 1, min(len(ds), i + 4)):
                pairs[(ds[i], ds[j])] += 1
    say("\nDocuments that share the most identical passages:")
    for (a, b), k in pairs.most_common(5):
        say(f"  {k:>5,} shared   {a[:36]}")
        say(f"  {'':>5}          {b[:36]}")
    say("\nThis counts exact repeats only; versions with small amendments are not included.")


def title_key(title):
    """A title with the amendment date and punctuation removed, so two versions
    of one document compare equal."""
    t = re.sub(r"\[[^\]]*\]", " ", (title or "").lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def parse_date(text):
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d-%m-%Y"):
        try:
            return datetime.strptime((text or "").strip(), fmt)
        except ValueError:
            pass
    m = re.search(r"(19|20)\d{2}", text or "")
    return datetime(int(m.group(0)), 1, 1) if m else datetime(1900, 1, 1)


def versions_report():
    """Documents that are an older version of another document with the same
    title. Only master circulars and regulations are treated as versions:
    a master circular replaces the last one, whereas two ordinary circulars
    called 'Circular for Mutual Funds' are different circulars."""
    docs = {}
    total = 0
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            total += 1
            d = docs.setdefault(r.get("document_id"), {"title": r.get("title") or "", "date": r.get("date") or "",
                                                        "category": r.get("category") or "", "chunks": 0})
            d["chunks"] += 1
    groups = defaultdict(list)
    for doc_id, d in docs.items():
        groups[(d["category"], title_key(d["title"]))].append((parse_date(d["date"]), doc_id, d))
    say(f"{len(docs):,} documents, {total:,} chunks.")
    for versioned in (("master_circulars", "regulations"),):
        old_docs = old_chunks = 0
        rows = []
        for (cat, key), members in groups.items():
            if cat not in versioned or len(members) < 2:
                continue
            members.sort(key=lambda m: m[0])
            older = members[:-1]
            old_docs += len(older)
            old_chunks += sum(m[2]["chunks"] for m in older)
            rows.append((sum(m[2]["chunks"] for m in older), len(members), members[0][0], members[-1][0], members[-1][2]["title"]))
        say(f"\nMaster circulars and regulations with a newer version of the same title:")
        say(f"  {old_docs:,} older documents holding {old_chunks:,} chunks ({100 * old_chunks / max(total, 1):.0f}% of the index).")
        for chunks, n, first, last, title in sorted(rows, reverse=True)[:6]:
            say(f"  {chunks:>6,} chunks in older versions   {n} versions, {first:%Y} to {last:%Y}   {' '.join(title.split())[:44]}")
    other = sum(len(m) - 1 for (cat, _k), m in groups.items() if len(m) > 1 and cat not in ("master_circulars", "regulations"))
    say(f"\n{other:,} other documents share a title with another document (mostly ordinary")
    say("circulars). They are NOT treated as versions: two circulars both called")
    say("'Circular for Mutual Funds' are different circulars, not a replacement.")


def historical_report():
    """How many chunks open with a note on what a provision USED to say, and how
    many passages the listed-company scope skips by their text."""
    from sebi_versions import is_historical
    from sebi_scopes import get_exclusions
    markers = [w[5:] for w in get_exclusions("listed_company") if w.startswith("text:")]
    n = hist = by_text = 0
    per_cat = Counter()
    samples = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            n += 1
            text = r.get("text") or ""
            low = text.lower()
            if any(m in low for m in markers):
                by_text += 1
            if is_historical(text):
                hist += 1
                per_cat[r.get("category") or "?"] += 1
                if len(samples) < 4 and n % 7 == 0:
                    samples.append((r.get("chunk_id"), " ".join(text.split())[:140]))
    say(f"{n:,} chunks in the corpus.")
    say(f"{hist:,} ({100 * hist / max(n, 1):.1f}%) open with a note on what a provision used to say.")
    say("  By category: " + ",  ".join(f"{c} {k:,}" for c, k in per_cat.most_common(5)))
    say("  Search moves these to the bottom of the results; none is deleted.")
    for cid, head in samples:
        say(f"\n  {cid[:60]}\n      {head}")
    say(f"\n{by_text:,} chunks mention {' or '.join(repr(m) for m in markers)};")
    say("the listed-company filing type skips them.")


def main(argv=None, retriever=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="*", type=int, help="Question numbers, as in compare_runs.")
    ap.add_argument("--duplicates", action="store_true", help="Report how much of the corpus repeats.")
    ap.add_argument("--versions", action="store_true", help="Report older versions of master circulars and regulations.")
    ap.add_argument("--historical", action="store_true", help="Report chunks that open with a note on what a provision used to say.")
    args = ap.parse_args(argv)
    if args.duplicates:
        duplicates_report()
    if args.versions:
        versions_report()
    if args.historical:
        historical_report()
    if args.questions:
        if retriever is None:
            import sebi_run_document as rd
            _c, retriever = rd.load_retriever()
        for q in args.questions:
            if not 1 <= q <= len(TEST_QUERIES):
                say(f"There is no question {q}; the test set has {len(TEST_QUERIES)}.")
                continue
            explain(q, retriever)
    if not (args.duplicates or args.versions or args.historical or args.questions):
        ap.print_help()


if __name__ == "__main__":
    main()
