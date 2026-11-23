"""
sebi_parse_document.py
======================
Split an uploaded filing (PDF or DOCX) into clauses the analysis stage
can judge.

WHY THIS IS NOT JUST text.split("\\n\\n"):

  The analysis stage judges ONE clause against retrieved regulations, so
  what counts as a clause determines what the whole system can find.

  Split too finely and you get fragments — "within thirty days" with no
  subject — which cannot be judged and will fill a report with
  NEEDS_REVIEW noise.

  Split too coarsely and one "clause" carries three separate obligations.
  The model returns a single verdict, so a violation in the second
  obligation is averaged away by compliance in the first and third.

  So this splits on the structure filings actually use — numbered
  clauses, lettered sub-clauses, paragraph breaks — and then drops
  fragments that cannot state an obligation on their own.

WHAT IT DISCARDS AND WHY:
  Page headers and footers repeated across pages, form field labels,
  tables of contents, signature blocks, and fragments too short to
  contain a subject and a verb. These are not clauses; feeding them to
  the model produces findings about nothing.

WHEN IT CANNOT PARSE:
  A scanned PDF with no text layer, or unbroken prose with no structure,
  is reported as such rather than emitted as garbage clauses. Design doc
  §1 lists full OCR as out of scope for v1; this makes that limitation
  visible instead of silently producing an empty analysis.

USAGE:
    python sebi_parse_document.py filing.pdf
    python sebi_parse_document.py filing.docx --json clauses.json
    python sebi_parse_document.py filing.pdf --min-chars 120
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, asdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# A clause needs a subject, a verb and an obligation. Real filing clauses
# are often short: "Employees must obtain pre-clearance for any trade
# exceeding ten lakh rupees" is 76 characters and is precisely the kind
# of rule this tool exists to check. An earlier 100-character floor
# discarded three genuine obligations from a five-clause test page.
# Fragments are excluded by the obligation-language and mid-sentence
# checks below, not by length alone.
MIN_CLAUSE_CHARS = 60

# Numbered or lettered clause markers at the start of a line. Filings use
# all of these, often nested: "3.", "3.1", "3.1.2", "(a)", "(iii)", "(1)".
CLAUSE_MARKER = re.compile(
    r"""^\s*(
        \d+\.\d+(\.\d+)*\.?      |   # 3.1  3.1.2
        \d+\.                    |   # 3.
        \([a-z]{1,3}\)           |   # (a) (iv)
        \([0-9]{1,2}\)           |   # (1)
        [a-z]\)                  |   # a)
        [ivxlIVXLC]{1,6}\.           # iv.
    )\s+""",
    re.VERBOSE,
)

# Markers appearing part-way through a line, for text that PDF extraction
# has reflowed. Requires preceding sentence-ending punctuation so that
# "...rupees (a) and (b) above" is not mistaken for a new clause.
MID_LINE_MARKER = re.compile(
    r"(?<=[.;:])\s+(\(?[a-z]{1,3}\)|\(?\d{1,2}\)|\d+\.\d+|\d+\.)\s+"
)

# Lines that are structure, not content.
BOILERPLATE = re.compile(
    r"""^\s*(
        page\s+\d+(\s+of\s+\d+)?           |
        \d+\s*\|\s*p\s*a\s*g\s*e           |
        table\s+of\s+contents              |
        annexure\s+[a-z0-9]*\s*$           |
        schedule\s+[ivxlc]+\s*$            |
        (yours|thanking)\s+(faithfully|sincerely|truly)  |
        (encl|cc)[:.]                      |
        signature\s*[:.]?\s*$              |
        date\s*[:.]?\s*$                   |
        place\s*[:.]?\s*$
    )""",
    re.VERBOSE | re.IGNORECASE,
)

# Words indicating the text states an obligation rather than being a
# heading, address block or definition list.
#
# Deliberately excludes nouns that double as verbs — "report",
# "disclosure", "signature". "ANNUAL REPORT" is a page header, not an
# obligation, and including "report" here caused headers to be protected
# from removal during testing. Modal verbs and unambiguous action verbs
# only.
OBLIGATION = re.compile(
    r"\b(shall|must|may not|required to|require[sd]\s+to|obliged|"
    r"prohibited|permitted|entitled to|undertakes?|agrees?\s+to|"
    r"will\s+(be\s+)?(disclose|submit|maintain|ensure|comply|report|"
    r"provide|inform|file|notify))\b",
    re.IGNORECASE,
)


@dataclass
class Clause:
    index: int
    text: str
    # Where it came from, so a finding can point back into the document.
    page: int | None = None
    marker: str | None = None


@dataclass
class ParseResult:
    clauses: list[Clause]
    source_path: str
    page_count: int = 0
    # Counts of what was dropped, so the user can see the parser's
    # judgement rather than wondering where their text went.
    dropped: dict = None
    warnings: list = None
    # List items folded into the clause that introduces them.
    merged_items: int = 0


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"))


def norm(text: str) -> str:
    """Collapse whitespace. PDF extraction preserves the original line
    wrapping, which would otherwise leave clauses full of mid-sentence
    breaks."""
    return re.sub(r"[ \t]+", " ", text).strip()


# ---------------------------------------------------------------- reading

def read_pdf(path: str) -> tuple[list[str], list[str]]:
    """Return (pages_text, warnings)."""
    import pdfplumber

    pages, warnings = [], []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")

    if not any(p.strip() for p in pages):
        warnings.append(
            "This PDF contains no extractable text — it is almost certainly a "
            "scan. OCR is out of scope for v1 (design doc §1), so this "
            "document cannot be analysed."
        )
    return pages, warnings


def read_docx(path: str) -> tuple[list[str], list[str]]:
    import docx

    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs]

    # Tables often carry real obligations in filings, so their cells are
    # included rather than silently dropped.
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    text = "\n".join(parts)
    warnings = [] if text.strip() else ["This DOCX contains no text."]
    return [text], warnings


def read_document(path: str) -> tuple[list[str], list[str]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext in (".docx", ".doc"):
        if ext == ".doc":
            return [], [".doc (old Word format) is not supported; save as .docx"]
        return read_docx(path)
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8", errors="replace") as f:
            return [f.read()], []
    return [], [f"Unsupported file type '{ext}'. Use PDF, DOCX or TXT."]


# ---------------------------------------------------------------- cleaning

def strip_repeated_lines(pages: list[str]) -> list[str]:
    """Remove headers and footers that repeat across most pages.

    Two kinds have to go. Identical lines ("ACME LTD ANNUAL REPORT") are
    caught by counting. Page numbers are not: "Page 1 of 3" and "Page 2
    of 3" differ, so counting never sees them repeat, and each one then
    gets absorbed into the end of whatever clause precedes it — which is
    how "...closure period. Page 1 of 3" ended up as a clause in testing.
    So numbering patterns are matched by shape as well as by frequency.
    """
    # Page-number shapes, matched per line regardless of how often they
    # occur. Deliberately narrow: only lines that are ENTIRELY a page
    # marker, so a clause mentioning "page 5 of the annexure" survives.
    page_number = re.compile(
        r"^\s*(page\s*\d+\s*(of\s*\d+)?|\d+\s*of\s*\d+|-\s*\d+\s*-|\d{1,3})\s*$",
        re.IGNORECASE,
    )

    pages = [
        "\n".join(l for l in p.splitlines() if not page_number.match(l))
        for p in pages
    ]

    if len(pages) < 3:
        return pages

    counts = Counter()
    for p in pages:
        for line in {l.strip() for l in p.splitlines() if l.strip()}:
            counts[line] += 1

    threshold = max(2, int(len(pages) * 0.6))
    # A repeated line is only furniture if it is BOTH short AND free of
    # obligation language. Length alone is not enough: "Employees must
    # obtain pre-clearance for trades exceeding ten lakh rupees" is 76
    # characters and was deleted by a length-only rule during testing.
    # Headers, footers and page markers never say "shall" or "must";
    # clauses do, however often they are repeated.
    furniture = {
        line for line, n in counts.items()
        if n >= threshold and len(line) <= 120 and not OBLIGATION.search(line)
    }

    cleaned = []
    for p in pages:
        kept = [l for l in p.splitlines() if l.strip() not in furniture]
        cleaned.append("\n".join(kept))
    return cleaned


def is_boilerplate(text: str) -> bool:
    t = norm(text)
    if not t:
        return True
    if BOILERPLATE.match(t):
        return True
    # A line that is almost all digits and punctuation is a table row or
    # page furniture, not a clause.
    alnum = sum(c.isalpha() for c in t)
    if alnum / max(len(t), 1) < 0.45:
        return True
    return False


def is_judgeable(text: str, min_chars: int) -> tuple[bool, str]:
    """Can the analysis stage do anything useful with this?"""
    t = norm(text)
    if len(t) < min_chars:
        return False, "too short"
    if is_boilerplate(t):
        return False, "boilerplate"
    if not OBLIGATION.search(t):
        return False, "no obligation language"
    # Starting lowercase means the sentence began elsewhere; the clause is
    # a fragment and cannot be judged on its own.
    if t[:1].islower():
        return False, "starts mid-sentence"
    return True, ""


# ---------------------------------------------------------------- splitting

def split_into_clauses(page_text: str) -> list[tuple[str | None, str]]:
    """Split one page into (marker, text) pairs.

    Splits at numbered/lettered markers where present, and at blank lines
    otherwise, because filings mix numbered clauses with plain narrative
    paragraphs in the same document.

    Markers are also detected mid-line. PDF text extraction frequently
    reflows "...within twenty four hours. (a) Employees must obtain
    pre-clearance..." onto one line, and splitting only at line starts
    silently swallowed the second clause during testing.
    """
    blocks = re.split(r"\n\s*\n", page_text)

    out: list[tuple[str | None, str]] = []
    for block in blocks:
        lines = block.splitlines()
        current_marker: str | None = None
        current: list[str] = []

        for line in lines:
            # A marker part-way through a line means two clauses were
            # reflowed together; break the line at each one.
            pieces = MID_LINE_MARKER.split(line)
            # split() with a capturing group yields [text, marker, text, ...]
            for i, piece in enumerate(pieces):
                if not piece or not piece.strip():
                    continue
                if MID_LINE_MARKER.fullmatch(piece.strip()) and i > 0:
                    if current:
                        out.append((current_marker, " ".join(current)))
                        current = []
                    current_marker = piece.strip()
                    continue

                m = CLAUSE_MARKER.match(piece)
                if m and current:
                    out.append((current_marker, " ".join(current)))
                    current = []
                if m:
                    current_marker = m.group(1).strip()
                    piece = piece[m.end():]
                if piece.strip():
                    current.append(piece.strip())

        if current:
            out.append((current_marker, " ".join(current)))

    return out


# A clause ending in a colon or dash opens a list: "An Insider shall not -"
# followed by (a), (b), (c). The substance of the rule lives in those items.
# Judged separately they are usually dropped (no "shall" in them, or too
# short), so only the heading was ever analysed. On a real insider-trading
# policy this left clauses such as "An Insider shall not, directly or
# indirectly, -" judged COMPLIANT with nothing after the dash to judge.
LIST_ITEM_MARKER = re.compile(
    r"^(\([a-z]{1,3}\)|\([0-9]{1,2}\)|[a-z]\)|[ivxlIVXLC]{1,6}\.)$")
OPENS_LIST = re.compile(r"[:\u2013\u2014-]\s*$")

# The model prompt also carries five retrieved passages, so one clause
# cannot grow without limit.
MAX_CLAUSE_CHARS = 1800


def group_list_items(blocks):
    """Fold list items into the clause that introduces them.

    blocks: (page, marker, text) in document order. Only items with a list
    marker, (a) (i) (1) a) and the like, are folded, and only after a
    clause that ends in a colon or dash. A numbered clause such as 5. or
    3.1 always starts a new clause, so a list stops where the numbering
    resumes. Returns [page, marker, text] entries and the number of items
    folded in.
    """
    grouped = []
    in_list = False
    merged = 0
    for page, marker, text in blocks:
        text = norm(text)
        if grouped and in_list and marker and LIST_ITEM_MARKER.match(marker):
            grouped[-1][2] += f" {marker} {text}"
            merged += 1
            continue
        grouped.append([page, marker, text])
        in_list = bool(OPENS_LIST.search(text))
    return grouped, merged


def parse_document(path: str, min_chars: int = MIN_CLAUSE_CHARS) -> ParseResult:
    pages, warnings = read_document(path)
    if not pages or not any(p.strip() for p in pages):
        return ParseResult(clauses=[], source_path=path, page_count=len(pages),
                           dropped={}, warnings=warnings or ["No text found."])

    pages = strip_repeated_lines(pages)

    clauses: list[Clause] = []
    dropped = Counter()

    raw = []
    for page_no, page_text in enumerate(pages, 1):
        for marker, text in split_into_clauses(page_text):
            raw.append((page_no if len(pages) > 1 else None, marker, text))

    grouped, merged_items = group_list_items(raw)

    for page, marker, text in grouped:
        t = norm(text)
        if len(t) > MAX_CLAUSE_CHARS:
            t = t[:MAX_CLAUSE_CHARS].rsplit(" ", 1)[0] + " [...]"
        ok, why = is_judgeable(t, min_chars)
        if not ok:
            dropped[why] += 1
            continue
        clauses.append(Clause(index=len(clauses), text=t, page=page,
                              marker=marker))

    if not clauses:
        warnings.append(
            "No judgeable clauses were found. The document may be a scan, a "
            "form, or unstructured prose without stated obligations."
        )

    return ParseResult(clauses=clauses, source_path=path,
                       page_count=len(pages), dropped=dict(dropped),
                       warnings=warnings, merged_items=merged_items)


# ---------------------------------------------------------------- output

def main():
    ap = argparse.ArgumentParser(description="Split a filing into clauses.")
    ap.add_argument("path", help="PDF, DOCX or TXT file to parse.")
    ap.add_argument("--min-chars", type=int, default=MIN_CLAUSE_CHARS,
                    help="Shortest text treated as a clause.")
    ap.add_argument("--json", help="Write the clauses to a JSON file.")
    ap.add_argument("--show", type=int, default=10,
                    help="How many clauses to print (0 for all).")
    args = ap.parse_args()

    if not os.path.exists(args.path):
        safe_print(f"File not found: {args.path}")
        return

    result = parse_document(args.path, args.min_chars)

    safe_print(f"File   : {result.source_path}")
    safe_print(f"Pages  : {result.page_count}")
    safe_print(f"Clauses: {len(result.clauses)}")
    if result.merged_items:
        safe_print(f"Merged : {result.merged_items} list items into their "
                   f"parent clauses")

    if result.dropped:
        safe_print("\nDropped as unjudgeable:")
        for why, n in sorted(result.dropped.items(), key=lambda kv: -kv[1]):
            safe_print(f"  {n:>5}  {why}")

    for w in (result.warnings or []):
        safe_print(f"\nWARNING: {w}")

    if result.clauses:
        show = result.clauses if args.show == 0 else result.clauses[:args.show]
        safe_print(f"\n{'=' * 70}")
        safe_print(f"FIRST {len(show)} CLAUSES")
        safe_print(f"{'=' * 70}")
        for c in show:
            loc = f"p{c.page}" if c.page else ""
            mark = f" {c.marker}" if c.marker else ""
            safe_print(f"\n[{c.index}]{(' ' + loc) if loc else ''}{mark}")
            safe_print(f"  {c.text[:300]}{'...' if len(c.text) > 300 else ''}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in result.clauses], f,
                      ensure_ascii=False, indent=2)
        safe_print(f"\nWrote {len(result.clauses)} clauses to {args.json}")


if __name__ == "__main__":
    main()
