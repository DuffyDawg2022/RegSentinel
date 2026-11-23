"""
sebi_context.py
===============
Pulls a short context line from the top of a document: its title and the first
plain sentence that is not an obligation. The retriever can add this to its
search, so a clause that never names its subject ("The tendering period shall
remain open for fifteen working days") is searched together with the document it
belongs to ("... acts as the acquirer in an open offer").

Nothing here calls a model or the network.
"""
import re

from sebi_parse_document import CLAUSE_MARKER, OBLIGATION, norm, read_document

MAX_CONTEXT_CHARS = 300


def document_context(path, max_chars=MAX_CONTEXT_CHARS):
    pages, _warnings = read_document(path)
    if not pages:
        return ""
    lines = [norm(l) for l in re.split(r"\n+", pages[0]) if l.strip()]
    title, intro = "", ""
    for line in lines:
        # Stop at the first clause: everything before it is title and preamble.
        if CLAUSE_MARKER.match(line) or OBLIGATION.search(line):
            break
        if "test document" in line.lower():        # label on the seeded test policies
            continue
        words = len(line.split())
        if not title and words <= 14:
            title = line
        elif not intro and words >= 8:
            intro = line
            break
    text = " ".join(p for p in (title, intro) if p)
    return text[:max_chars].rsplit(" ", 1)[0] if len(text) > max_chars else text


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        print(f, "->", repr(document_context(f)))
