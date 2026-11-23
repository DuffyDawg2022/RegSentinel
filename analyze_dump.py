"""
analyze_dump.py
===============
Reads retrieval_dump.json (made by record_retrieval.py) and answers two questions
with numbers. No model, no GPU. Takes a few seconds.

  1. THE FLOOR: if the best passage's reranker score is below X, call the clause
     "no rule found". Which X catches clauses with no rule, without hiding clauses
     that do have a rule?
  2. THE FIGURE CHECK ACROSS PASSAGES: if the clause says "60 days" and another
     top-5 passage says a different number of days, send it to a person.
     How many correct clauses would that wrongly send?

Run:   python analyze_dump.py [retrieval_dump.json] > dump_analysis.txt
"""
import json
import sys

from sebi_figures import extract_quantities

PATH = sys.argv[1] if len(sys.argv) > 1 else "retrieval_dump.json"
data = json.load(open(PATH, encoding="utf-8"))
items = data["items"]
TOPK = 5          # the model sees five passages


def top_score(it):
    return max((p["score"] for p in it["passages"]), default=0.0)


def latest_status(it):
    s = it.get("saved") or []
    return s[-1]["status"] if s else None


def short(it, n=70):
    return " ".join(it["text"].split())[:n]


def truth(it):
    """What we know about whether a rule exists."""
    k = it["kind"]
    if k == "control":
        return "no_rule"
    if k == "benchmark":
        return "no_rule" if it.get("group") == "out_of_scope" else "rule"
    if k == "retrieval_test":
        return "rule"
    return "unknown"          # real clauses: judged by eye below


# ---------------------------------------------------------------- part 1
print("=" * 78)
print("PART 1. RERANKER SCORE OF THE BEST PASSAGE")
print("=" * 78)
print("\nItems we KNOW have no rule (out-of-scope benchmarks + controls):")
for it in sorted((i for i in items if truth(i) == "no_rule"), key=top_score):
    print(f"  {top_score(it):8.4f}  {short(it)}")

print("\nItems we KNOW have a rule (benchmarks + retrieval questions), lowest 12:")
known = [i for i in items if truth(i) == "rule"]
for it in sorted(known, key=top_score)[:12]:
    print(f"  {top_score(it):8.4f}  {it['kind']:<14} {short(it)}")

print("\nReal clauses with a LOW best score (below 0.5), with the saved verdict:")
print("  (you decide by eye whether a rule really governs each one)")
for it in sorted((i for i in items if i["kind"] == "clause" and top_score(i) < 0.5),
                 key=top_score):
    print(f"  {top_score(it):8.4f}  {str(latest_status(it)):<14} {short(it)}")

print("\nFLOOR SWEEP (best score below X  ->  'no rule found')")
print(f"  {'X':>6} {'caught no-rule':>16} {'hidden known-rule':>19} {'real clauses hit':>18}")
nr = [i for i in items if truth(i) == "no_rule"]
for x in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
    a = sum(top_score(i) < x for i in nr)
    b = sum(top_score(i) < x for i in known)
    c = sum(top_score(i) < x for i in items if i["kind"] == "clause")
    print(f"  {x:6.2f} {a:>8}/{len(nr):<7} {b:>10}/{len(known):<8} {c:>18}")

# ---------------------------------------------------------------- part 2
print("\n" + "=" * 78)
print("PART 2. FIGURE CHECK ACROSS THE TOP-5 PASSAGES")
print("=" * 78)
print("""
A = flag if ANY top-5 passage gives a different number for a unit the clause uses.
B = flag only if NO top-5 passage contains the clause's own number.
Only clauses whose saved verdict is COMPLIANT are checked (that is what the
check would act on).
""")


def figure_notes(it, mode):
    clause = extract_quantities(it["text"])
    if not clause:
        return []
    psg = {}
    for p in it["passages"][:TOPK]:
        for kind, val in extract_quantities(p["text"]):
            psg.setdefault(kind, set()).add(val)
    notes = []
    for kind in dict.fromkeys(k for k, _ in clause):
        mine = {v for k, v in clause if k == kind}
        theirs = psg.get(kind, set())
        if not theirs:
            continue
        if mode == "A" and (theirs - mine):
            notes.append(f"{kind}: clause {sorted(mine)} vs passages {sorted(theirs)}")
        if mode == "B" and not (mine & theirs):
            notes.append(f"{kind}: clause {sorted(mine)} vs passages {sorted(theirs)}")
    return notes


comp = [i for i in items if i["kind"] == "clause" and latest_status(i) == "COMPLIANT"]
has_fig = [i for i in comp if extract_quantities(i["text"])]
print(f"COMPLIANT clauses: {len(comp)}.  Of those, clauses that state any figure: {len(has_fig)}")
for mode in ("A", "B"):
    hit = [(i, figure_notes(i, mode)) for i in has_fig]
    hit = [(i, n) for i, n in hit if n]
    print(f"\nVariant {mode}: would send {len(hit)} of {len(comp)} COMPLIANT clauses to a person")
    for it, n in hit:
        print(f"  - [{it.get('document','')}] {short(it, 60)}")
        for line in n[:3]:
            print(f"        {line}")

print("\nKNOWN MISS TO CHECK BY EYE: quarterly results (60 days vs the real 45).")
for it in items:
    if "quarterly financial results" in it["text"].lower() and "sixty days" in it["text"].lower():
        for mode in ("A", "B"):
            print(f"  variant {mode}: {figure_notes(it, mode) or 'not flagged'}")


# ---- variant C: only compare numbers that sit in sentences about the same thing
import re
_STOP = set("the a an of to in on at by for and or shall be is are as with that this such any each "
            "from than other not its it which within after before under per cent days day hours hour "
            "months month years year working trading calendar".split())


def _words(sentence):
    return {w for w in re.findall(r"[a-z]{4,}", sentence.lower()) if w not in _STOP}


def _sentences(text):
    return [t for t in re.split(r"(?<=[.;:])\s+", text) if t.strip()]


def near_notes(it, min_overlap):
    notes = []
    csent = [(s, _words(s), extract_quantities(s)) for s in _sentences(it["text"])]
    csent = [c for c in csent if c[2]]
    for p in it["passages"][:TOPK]:
        for ps in _sentences(p["text"]):
            pq = extract_quantities(ps)
            if not pq:
                continue
            pw = _words(ps)
            for cs, cw, cq in csent:
                if len(cw & pw) < min_overlap:
                    continue
                for kind in {k for k, _ in cq}:
                    mine = {v for k, v in cq if k == kind}
                    theirs = {v for k, v in pq if k == kind}
                    if theirs and not (mine & theirs):
                        notes.append(f"{kind}: clause {sorted(mine)} vs {sorted(theirs)} "
                                     f"(shared: {', '.join(sorted(cw & pw))[:50]})")
    return list(dict.fromkeys(notes))


print("\n" + "-" * 78)
print("Variant C: flag only when a passage sentence about the SAME THING gives another number")
for ov in (3, 4, 5):
    hit = [(i, near_notes(i, ov)) for i in has_fig]
    hit = [(i, n) for i, n in hit if n]
    print(f"\n  C with at least {ov} shared words: sends {len(hit)} of {len(comp)} COMPLIANT clauses")
    for it, n in hit:
        print(f"    - [{it.get('document','')}] {short(it, 55)}")
        for line in n[:2]:
            print(f"          {line}")
    for it in items:
        if "quarterly financial results" in it["text"].lower() and "sixty days" in it["text"].lower():
            print(f"    quarterly results miss: {'CAUGHT' if near_notes(it, ov) else 'not caught'}")

# ---- Part 3: the guards as shipped (sebi_guards.py: B + C, minutes/hours/days compared together)
from sebi_guards import passage_figure_notes, same_subject_notes

print("\n" + "=" * 78)
print("PART 3. THE FIGURE GUARDS AS SHIPPED (B + C, with time units compared together)")
print("=" * 78)
flagged = []
for it in comp:
    texts = [p["text"] for p in it["passages"][:5]]
    notes = [t for _k, t in passage_figure_notes(it["text"], texts)] + \
            [t for _k, t in same_subject_notes(it["text"], texts)]
    if notes:
        flagged.append((it, list(dict.fromkeys(notes))))
print(f"\nWould send {len(flagged)} of {len(comp)} COMPLIANT clauses to a person:")
for it, notes in flagged:
    print(f"  - [{it.get('document','')}] {short(it, 55)}")
    for n in notes[:2]:
        print(f"        {n[:150]}")
