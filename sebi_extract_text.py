"""
sebi_extract_text.py
=====================
Step 1c-1f of RegSentinel: turn downloaded SEBI PDFs into clean,
chunked text with metadata, ready for embedding in Step 2.

WHAT THIS DOES, IN ORDER:
  1. Reads sebi_download_log.csv to find every PDF that downloaded
     successfully (and its title/date/category/source_url).
  2. Opens each PDF with pdfplumber and pulls out the raw text,
     page by page.
  3. Cleans it: strips page-number lines and repeated header/footer
     junk that isn't part of the actual regulation text.
  4. Splits the cleaned text into ~8 chunks per document (roughly
     equal-sized pieces, cut at paragraph boundaries so we don't
     slice a sentence in half).
  5. Saves everything into one JSON Lines file (sebi_chunks.jsonl) —
     one line per chunk, with its text plus metadata (title, category,
     date, source_url, circular_no) attached. This is exactly the
     shape Step 2 (building the vector index) will read.

Resumable: keeps a small log (sebi_extract_log.csv) of which PDFs
are already processed, so re-running after a crash/interrupt just
picks up where it left off instead of re-processing everything.

USAGE:
    pip install pdfplumber
    python sebi_extract_text.py
"""

import csv
import json
import os
import re

import pdfplumber

DOWNLOAD_LOG = "sebi_download_log.csv"
EXTRACT_LOG = "sebi_extract_log.csv"
OUTPUT_FILE = "sebi_chunks.jsonl"
# Maximum characters per chunk. Sized to fit within the embedding model's
# input window (all-MiniLM-L6-v2 reads ~256 tokens ≈ 1,000 characters and
# silently truncates beyond that), so every chunk stays fully searchable.
MAX_CHUNK_CHARS = 1000

EXTRACT_LOG_FIELDS = ["local_path", "status", "num_chunks"]


def load_downloaded_docs() -> list[dict]:
    """Read the download log and keep only the successfully downloaded
    rows (dedup by local_path, keeping the latest status for each,
    since a retried download can appear more than once)."""
    docs = {}
    with open(DOWNLOAD_LOG, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("local_path"):
                docs[row["local_path"]] = row
    return [d for d in docs.values() if d.get("status") == "downloaded"]


def load_extract_log() -> dict:
    done = {}
    if os.path.exists(EXTRACT_LOG):
        with open(EXTRACT_LOG, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done[row["local_path"]] = row
    return done


def append_extract_log(row: dict):
    file_exists = os.path.exists(EXTRACT_LOG)
    with open(EXTRACT_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXTRACT_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def extract_raw_text(pdf_path: str) -> str:
    """Pull text out of every page and join it with clear page breaks
    (the page breaks help the cleaning step spot repeated footers)."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return "\n\f\n".join(pages)  # \f marks a page boundary


def clean_text(raw_text: str) -> str:
    """Strip page numbers and lines that repeat identically on almost
    every page (headers/footers), which aren't part of the actual
    regulation content and would otherwise pollute every chunk."""
    pages = raw_text.split("\n\f\n")
    page_lines = [p.splitlines() for p in pages]

    # Find lines that appear on most pages (likely header/footer noise).
    from collections import Counter
    line_counts = Counter()
    for lines in page_lines:
        for line in set(l.strip() for l in lines if l.strip()):
            line_counts[line] += 1

    num_pages = max(len(page_lines), 1)
    noisy_lines = {
        line for line, count in line_counts.items()
        if count >= max(2, num_pages * 0.6)  # appears on 60%+ of pages
    }

    page_number_pattern = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)

    cleaned_pages = []
    for lines in page_lines:
        kept = [
            line for line in lines
            if line.strip() not in noisy_lines
            and not page_number_pattern.match(line.strip())
        ]
        cleaned_pages.append("\n".join(kept))

    full_text = "\n\n".join(cleaned_pages)
    # Collapse 3+ blank lines down to 2, and trim trailing whitespace per line.
    full_text = re.sub(r"[ \t]+\n", "\n", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    return strip_undecodable(full_text).strip()


def strip_undecodable(text: str) -> str:
    """Remove '(cid:NNN)' placeholders and drop lines that are mostly
    unreadable.

    Some SEBI circulars are bilingual (Hindi + English). The Hindi is
    embedded with a font pdfplumber can't map to real characters, so it
    comes out as '(cid:464)(cid:287)' noise instead of text. Feeding that
    into the model would produce nonsense findings, so we strip the
    placeholders and discard any line left with too little real content,
    keeping the English portions that extracted cleanly.
    """
    cleaned_lines = []
    for line in text.splitlines():
        stripped = re.sub(r"\(cid:\d+\)", "", line)
        # Preserve blank lines: they mark paragraph boundaries, which the
        # chunker relies on to split documents sensibly. (Dropping them
        # collapses an entire document into one unsplittable paragraph.)
        if not stripped.strip():
            cleaned_lines.append("")
            continue
        # A line that was mostly cid-codes leaves behind stray punctuation
        # and spaces — keep it only if enough real word characters survive.
        letters = len(re.findall(r"[A-Za-z0-9]", stripped))
        if letters == 0:
            continue
        if letters / max(len(stripped.strip()), 1) < 0.5:
            continue  # more junk than content
        cleaned_lines.append(stripped.rstrip())
    return "\n".join(cleaned_lines)


def readable_ratio(text: str) -> float:
    """Fraction of characters that are plain readable content — used to
    decide whether a document survived extraction well enough to trust."""
    if not text:
        return 0.0
    readable = len(re.findall(r"[A-Za-z0-9\s.,;:()\-/'\"]", text))
    return readable / len(text)


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split the document into retrieval-sized chunks at paragraph
    boundaries.

    Chunk size is capped rather than derived from document length. The
    embedding model used in Step 2 (all-MiniLM-L6-v2) only reads about
    256 tokens (~1,000 characters) per chunk and silently truncates the
    rest, so a chunk sized as "one eighth of a 500-page regulation"
    would have almost all of its content ignored at search time. A fixed
    ceiling keeps every chunk fully searchable, whether the source is a
    2-page circular or a 500-page regulation.

    An overly long single paragraph (common in dense legal text with no
    blank lines) is split further on sentence boundaries so no chunk
    exceeds the cap.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    # Break any paragraph that alone exceeds the cap into sentence-sized pieces.
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        sentences = re.split(r"(?<=[.;:])\s+", para)
        buf = ""
        for s in sentences:
            if buf and len(buf) + len(s) + 1 > max_chars:
                pieces.append(buf.strip())
                buf = s
            else:
                buf = f"{buf} {s}".strip()
            # A single sentence longer than the cap (rare) gets hard-split.
            while len(buf) > max_chars:
                pieces.append(buf[:max_chars].strip())
                buf = buf[max_chars:]
        if buf.strip():
            pieces.append(buf.strip())

    # Group consecutive pieces up to the cap.
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in pieces:
        if current and current_len + len(piece) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(piece)
        current_len += len(piece) + 2
    if current:
        chunks.append("\n\n".join(current))

    return chunks


def process_doc(doc: dict, out_f):
    local_path = doc["local_path"]
    try:
        raw = extract_raw_text(local_path)
        cleaned = clean_text(raw)
        chunks = split_into_chunks(cleaned)

        if not chunks:
            # Empty text almost always means this PDF is a scanned
            # image with no embedded text layer — OCR is out of scope
            # for v1 (see design doc §1 "Out of scope"), so we just
            # flag it instead of silently producing nothing.
            append_extract_log({"local_path": local_path, "status": "empty_no_text_layer", "num_chunks": 0})
            print(f"  SKIPPED (no text layer, likely scanned): {local_path}")
            return

        # Quality gate: if what survived cleaning is still mostly
        # unreadable, this document can't be trusted in the regulation
        # index — a garbled citation is worse than a missing one
        # (design doc §6.1). Flag it rather than let it through.
        ratio = readable_ratio(cleaned)
        if ratio < 0.85:
            append_extract_log({
                "local_path": local_path,
                "status": f"low_quality_text_{ratio:.2f}",
                "num_chunks": 0,
            })
            print(f"  SKIPPED (text {ratio:.0%} readable, likely bad font encoding): {local_path}")
            return

        doc_id = os.path.splitext(os.path.basename(local_path))[0]
        for i, chunk_text in enumerate(chunks):
            record = {
                "chunk_id": f"{doc_id}_chunk{i}",
                "document_id": doc_id,
                "chunk_index": i,
                "category": doc.get("category", ""),
                "title": doc.get("title", ""),
                "date": doc.get("date", ""),
                "circular_no": doc.get("circular_no", ""),
                "source_url": doc.get("detail_url", ""),
                "text": chunk_text,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

        append_extract_log({"local_path": local_path, "status": "done", "num_chunks": len(chunks)})
        print(f"  extracted {len(chunks)} chunks: {local_path}")
    except Exception as e:
        append_extract_log({"local_path": local_path, "status": f"error:{e}", "num_chunks": 0})
        print(f"  FAILED: {local_path} -> {e}")


def main():
    docs = load_downloaded_docs()
    done = load_extract_log()
    print(f"Found {len(docs)} downloaded PDFs to process.")

    # Append mode: we never overwrite sebi_chunks.jsonl, so re-running
    # after a crash just adds the remaining documents' chunks.
    with open(OUTPUT_FILE, "a", encoding="utf-8") as out_f:
        for doc in docs:
            local_path = doc["local_path"]
            if local_path in done and done[local_path].get("status") == "done":
                print(f"  already done, skipping: {local_path}")
                continue
            process_doc(doc, out_f)

    print(f"\nDone. Chunks saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
