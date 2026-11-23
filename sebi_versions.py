"""
sebi_versions.py
================
Which documents in the index are OLDER VERSIONS of a newer one?

WHY
  SEBI replaces its master circulars every year or two, and re-issues
  regulations "as last amended". The index holds all of them: 35% of it is an
  older version of some document that has a newer one, with ten versions of the
  Mutual Funds master circular alone. A compliance check should judge a filing
  against the rules in force, and an older version can be quoted with the same
  confidence as the current one.

WHAT COUNTS AS A VERSION
  Only master circulars and regulations, because only those replace their
  predecessors. Two ordinary circulars both titled "Circular for Mutual Funds"
  are different circulars, and hiding one would hide a real rule. Documents
  are matched by title, ignoring case, punctuation and the bracketed "[Last
  amended on ...]". The newest by date is the current one.

  Caution is built in: a document whose date cannot be read is never hidden,
  and a title that appears once is never touched.

NOTHING IS DELETED
  This only produces a list of document ids. Search can leave them out, and
  with --all-versions it can put them back.
"""
import json
import os
import re
from datetime import datetime

VERSIONED = ("master_circulars", "regulations")
_cache = {}

# Footnotes in a regulation record what a provision USED to say, and they end up
# in chunks of their own. Quoted as if current, they mislead: a finding once
# compared an Infosys policy with a 60-day deadline taken from such a footnote
# about not-for-profit organisations. These phrases only count near the start of
# a chunk, where a footnote opens, so a current provision that happens to mention
# an earlier version further in is not caught.
HISTORICAL_MARKERS = (
    "prior to the substitution", "prior to substitution", "prior to its substitution",
    "prior to the amendment", "prior to amendment", "prior to its omission",
    "prior to omission", "before the substitution", "before its substitution",
    "provision read as under", "earlier read as", "originally read as",
    "previously read as",
)


def is_historical(text, window=200):
    """True if the passage opens with a note on what a provision used to say."""
    head = " ".join((text or "").lower().split())[:window]
    return any(m in head for m in HISTORICAL_MARKERS)


def title_key(title):
    """A title with the amendment note and punctuation removed."""
    t = re.sub(r"\[[^\]]*\]", " ", (title or "").lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def parse_date(text):
    """A date, or None if it cannot be read."""
    text = (text or "").strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    m = re.search(r"\b(19|20)\d{2}\b", text)
    return datetime(int(m.group(0)), 1, 1) if m else None


def _chunks_path(chunks_file):
    if chunks_file:
        return chunks_file
    try:
        from sebi_config import CHUNKS_FILE
        return CHUNKS_FILE
    except Exception:
        return "sebi_chunks.jsonl"


def superseded_documents(chunks_file=None, refresh=False):
    """{document_id: {"title", "date", "newer_id", "newer_date"}} for every
    older version. Empty if the chunk file is missing. Cached per process."""
    path = _chunks_path(chunks_file)
    try:
        st = os.stat(path)
    except OSError:
        return {}
    key = (path, st.st_mtime, st.st_size)
    if not refresh and _cache.get("key") == key:
        return _cache["value"]

    first = {}                              # document id -> its first chunk's facts
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            first.setdefault(r.get("document_id"), (r.get("category"), r.get("title"), r.get("date")))

    groups = {}
    for doc_id, (cat, title, date) in first.items():
        if cat not in VERSIONED or not title_key(title):
            continue
        d = parse_date(date)
        if d is None:
            continue                         # unknown age: never hidden
        groups.setdefault((cat, title_key(title)), []).append((d, doc_id, title, date))

    out = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (m[0], m[1]))
        newest = members[-1]
        for d, doc_id, title, date in members[:-1]:
            out[doc_id] = {"title": title, "date": date, "newer_id": newest[1], "newer_date": newest[3]}
    _cache["key"], _cache["value"] = key, out
    return out


def superseded_ids(chunks_file=None):
    """The set of document ids that are older versions."""
    return set(superseded_documents(chunks_file))
