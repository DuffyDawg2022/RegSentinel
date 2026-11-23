"""
test_context.py
===============
Does giving the search the document's title and opening sentence help it find
the RIGHT REGULATION for each clause? No model call, so it needs no Ollama; it
takes about five minutes.

  python test_context.py seeded_policy_3.docx seeded_policy_3_key.json --expect "Substantial Acquisition" --scope listed_company

Three ways of searching are compared, clause by clause:
  none      the clause alone (how the tool works today)
  gather    the document context is added when CANDIDATES are gathered
  both      the context is also used by the reranker

"Right regulation" means the passage's title contains the --expect text. Only
clauses the key says have a governing rule are counted (not unrelated ones).
"""
import argparse
import json
import sys

from sebi_context import document_context
from sebi_parse_document import parse_document
from sebi_run_document import load_retriever

MODES = [("none", False, False), ("gather", True, False), ("both", True, True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("document")
    ap.add_argument("key")
    ap.add_argument("--expect", required=True,
                    help="text the right regulation's title contains")
    ap.add_argument("--scope", default="listed_company")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    key = json.load(open(args.key, encoding="utf-8"))["clauses"]
    parsed = parse_document(args.document)
    context = document_context(args.document)
    print(f"Context line: {context!r}\n")

    exclusions = []
    if args.scope:
        from sebi_scopes import get_exclusions
        exclusions = get_exclusions(args.scope) or []
    kw = {"exclude_titles": exclusions} if exclusions else {}
    try:
        from sebi_versions import superseded_ids
        older = superseded_ids()
        if older:
            kw["exclude_docs"] = older
        kw["demote_historical"] = True
    except Exception:
        pass

    _collection, retriever = load_retriever()
    want = args.expect.lower()
    rows, totals = [], {m[0]: {"top1": 0, "top5": 0} for m in MODES}
    counted = 0

    for c in parsed.clauses:
        entry = next((k for k in key if k["snippet"].lower() in c.text.lower()), None)
        if entry is None or entry.get("expected") == "not_applicable":
            continue
        counted += 1
        cells = []
        for name, use_ctx, in_rerank in MODES:
            extra = {"context": context, "context_in_rerank": in_rerank} if use_ctx else {}
            docs, metas, _ids, _sim = retriever.search(
                c.text, top_k=args.top_k, candidates=30, **kw, **extra)
            titles = [(m.get("title") or "").lower() for m in metas]
            top1 = bool(titles) and want in titles[0]
            top5 = any(want in t for t in titles)
            totals[name]["top1"] += top1
            totals[name]["top5"] += top5
            score = (retriever.last_scores or [0])[0]
            cells.append((top1, top5, score, (metas[0].get("title") or "")[:38] if metas else ""))
        rows.append((c.index + 1, c.text[:34], cells))
        print(f"  clause {c.index + 1:>2} done", flush=True)

    print("\n" + "=" * 100)
    print(f"{'clause':<8}{'text':<36}" + "".join(f"{m[0]:<26}" for m in MODES))
    print("-" * 100)
    for n, text, cells in rows:
        line = f"{n:<8}{text:<36}"
        for top1, top5, score, _t in cells:
            mark = "top1" if top1 else ("top5" if top5 else "MISS")
            line += f"{mark:<6}score {score:<5.2f}{'':<12}"
        print(line)
    print("=" * 100)
    print(f"Right regulation among {counted} clauses that have a governing rule:\n")
    for name, _c, _r in MODES:
        t = totals[name]
        print(f"  {name:<8} first result {t['top1']:>2}/{counted}    "
              f"anywhere in top {args.top_k} {t['top5']:>2}/{counted}")
    print("\nWhere the first result changed, the cited title was:")
    for n, text, cells in rows:
        if len({c[3] for c in cells}) > 1:
            print(f"  clause {n}: " + "  |  ".join(f"{m[0]}: {c[3]}" for m, c in zip(MODES, cells)))


if __name__ == "__main__":
    sys.exit(main())
