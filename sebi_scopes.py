"""
sebi_scopes.py
==============
"Filing type" scopes: which regulations a search should skip.

THE PROBLEM THIS SOLVES
  SEBI repeats the same provisions in the rules for every kind of regulated
  entity. The vigil-mechanism sentence, for instance, appears word for word
  in the Infrastructure Investment Trusts rules, in guidelines to stock
  exchanges, and in the listing rules for companies. A search cannot tell
  which copy applies to the filer, so a listed company's whistleblower
  clause came back matched to four passages written for other kinds of
  entity, and a "60-day deadline" from one of them was quoted as if it
  bound the company.

HOW A SCOPE WORKS
  A scope is a list of words. Any regulation whose title contains one of
  them is skipped during the search. It is an exclusion list, not an
  allow-list: anything not named stays available, so a circular with an
  unusual title is not lost by accident.

  "all" skips nothing, which is the behaviour before scopes existed.

CHECK IT AGAINST YOUR OWN CORPUS BEFORE TRUSTING IT
    python sebi_scopes.py                       # what listed_company skips
    python sebi_scopes.py listed_company --titles   # every title it skips
"""
import json
import sys
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Regulations written for kinds of entity other than a listed company.
_OTHER_ENTITY = [
    "mutual fund", "asset management compan", "collective investment",
    "real estate investment trust", "reits",
    "infrastructure investment trust", "invits",
    "debenture trustee", "credit rating", "esg rating",
    "clearing corporation", "market infrastructure",
    "depositories and participants", "depositories act",
    "master circular for depositories",
    "stock broker", "stockbroker", "investment adviser", "research analyst",
    "portfolio manager", "alternative investment fund", "venture capital",
    "foreign portfolio investor", "custodian",
    "registrars to an issue", "share transfer agent",
    "merchant banker", "bankers to an issue", "kyc registration agency",
    "intermediaries", "commodity", "exchange traded derivatives",
    "bond platform", "securities lending",
    # Found missing when a listed company's clause came back matched to the
    # KYC Registration Agency regulations, whose title reads "KYC (Know Your
    # Client) Registration Agency" and so slipped past "kyc registration
    # agency", and to the Index Providers regulations.
    "registration agency", "index provider", "underwriter", "vault manager",
    "self-regulatory organi", "self regulatory organi",
]

# Replaced by the Listing Obligations and Disclosure Requirements
# Regulations in 2015, so still in the index but no longer the rule.
_SUPERSEDED = ["listing agreement"]

# SEBI's own staffing rules, never relevant to a company's filing.
_SEBI_INTERNAL = ["employees' service", "employees\u2019 service",
                  "terms and conditions of service"]

# Passages about entities that are not listed companies, inside regulations that
# are otherwise relevant. An entry starting "text:" is matched against the
# passage, not the title. A finding once compared an Infosys policy with a
# 60-day deadline for not-for-profit organisations on the social stock exchange,
# which the Listing Obligations Regulations also cover.
_OTHER_ENTITY_TEXT = ["text:not for profit organi", "text:social stock exchange"]

SCOPES = {
    "all": [],
    "listed_company": _OTHER_ENTITY + _SUPERSEDED + _SEBI_INTERNAL + _OTHER_ENTITY_TEXT,
}


def get_exclusions(name):
    """Words to skip for a scope name; empty for 'all' or None."""
    if not name:
        return []
    if name not in SCOPES:
        raise ValueError(
            f"Unknown scope '{name}'. Choose from: {', '.join(SCOPES)}")
    return list(SCOPES[name])


def is_excluded(title, exclusions):
    """True if the regulation's title contains any excluded word."""
    t = (title or "").lower()
    return any(word in t for word in exclusions if not word.startswith("text:"))


def preview(name, chunks_file="sebi_chunks.jsonl", show_titles=False):
    """Print how much of the corpus a scope would skip."""
    all_words = get_exclusions(name)
    words = [w for w in all_words if not w.startswith("text:")]       # title words
    total = skipped = 0
    docs_total, docs_skipped = set(), {}
    per_word = Counter()
    try:
        f = open(chunks_file, encoding="utf-8")
    except OSError:
        print(f"Can't open {chunks_file}. Run this inside the sebi_scraper folder.")
        return
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = r.get("title") or ""
            doc = r.get("document_id") or title
            total += 1
            docs_total.add(doc)
            low = title.lower()
            hit = next((w for w in words if w in low), None)
            if hit:
                skipped += 1
                docs_skipped[doc] = (title, hit)
                per_word[hit] += 1

    pct = 100 * skipped / total if total else 0
    print(f"Scope '{name}': skips {skipped:,} of {total:,} chunks ({pct:.0f}%), "
          f"{len(docs_skipped):,} of {len(docs_total):,} documents")
    if not words:
        return
    print("\nChunks skipped, by the word that matched:")
    for w, n in per_word.most_common():
        print(f"  {n:>6,}  {w}")
    unused = [w for w in words if w not in per_word]
    if unused:
        print(f"\nMatched nothing in this corpus: {', '.join(unused)}")
    titles = sorted(set(docs_skipped.values()), key=lambda x: x[0].lower())
    shown = titles if show_titles else titles[:15]
    print(f"\nSkipped titles ({len(shown)} of {len(titles)} shown), "
          f"with the word that matched:")
    for t, word in shown:
        print(f"  [{word}] {' '.join(t.split())[:80]}")
    if not show_titles and len(titles) > len(shown):
        print("  (use --titles to see them all)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    preview(args[0] if args else "listed_company", show_titles="--titles" in sys.argv)
