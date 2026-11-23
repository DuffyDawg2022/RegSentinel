"""
sebi_ocr_gemini.py
==================
Recover the SEBI documents the text extraction could not read: scanned PDFs
with no text layer, and bilingual circulars whose Hindi came out as garbage.

THE PRIVACY LINE (design doc section 6.5)
  This is a BUILD-PHASE tool. It sends public SEBI documents to Google's
  Gemini service for OCR and translation. That is allowed because those
  documents are already public. It must never be used on a company's filing,
  which has to stay on this computer. The code enforces this: it only reads
  PDFs inside the "downloads" folder that the scraper filled.

WHAT IT DOES, IN STAGES (each stage is a separate command)
  1. PLAN     python sebi_ocr_gemini.py
              Lists the documents that failed extraction, with page counts.
              Sends NOTHING anywhere. This is the default.
  2. TRY      python sebi_ocr_gemini.py --model ID --limit 3 --go
              Sends the first few documents. Then run --review to read them.
  3. RUN      python sebi_ocr_gemini.py --model ID --go
              Sends the rest. Resumable: documents already done are skipped.
              Give several models, comma separated, and the next is tried
              whenever one is busy, over its daily limit or unavailable:
                  --model gemini-3.6-flash,gemini-3.8-flash,gemini-3.5-flash
     FINDING A MODEL THAT WORKS
              python sebi_ocr_gemini.py --probe
              Tests each plain flash model with one tiny text request and
              says which are usable, over their daily limit, or unavailable.
  4. MERGE    python sebi_ocr_gemini.py --merge
              Adds the recovered text to sebi_chunks.jsonl (a backup is kept),
              then you add it to the index without rebuilding everything.

WHY NOT JUST TRUST THE OUTPUT
  A model reading a page can drop text or invent it, and a machine
  translation of a legal provision can shift its meaning. So:
    - the output is checked (enough text for the page count, and mostly
      readable English) and rejected if it is not;
    - a document with any translated page is titled "[OCR; parts
      machine-translated from Hindi]", so a citation shows where the text
      came from;
    - nothing is added to the index until you have read samples (--review)
      and run --merge yourself.

SETUP
    pip install google-genai
    set GEMINI_API_KEY=your-key        (this Command Prompt window only)
    python sebi_ocr_gemini.py --list-models
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import time
from collections import Counter

from sebi_extract_text import (
    MAX_CHUNK_CHARS, load_downloaded_docs, load_extract_log, readable_ratio,
    split_into_chunks,
)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CHUNKS_FILE = "sebi_chunks.jsonl"
OCR_CHUNKS_FILE = "sebi_ocr_chunks.jsonl"
OCR_LOG = "sebi_ocr_log.csv"
OCR_LOG_FIELDS = ["local_path", "status", "chunks", "pages", "note"]
BM25_CACHE = "bm25_index.pkl"
ALLOWED_DIR = "downloads"

BATCH_PAGES = 12                    # pages per request; keeps each answer short
INLINE_LIMIT_BYTES = 18 * 1024 * 1024
MIN_CHARS_PER_PAGE = 100
MIN_READABLE = 0.85                 # same bar the original extraction used

PROMPT = """You are transcribing a scanned SEBI (Securities and Exchange Board of India) document so that it can be searched. Follow these rules exactly.

1. Copy the English text exactly as printed. Do not summarise, shorten, reorder, correct or explain anything.
2. If a page has both Hindi and English, output the English text only.
3. If a page has Hindi only, first check whether it is simply the Hindi version of English text that appears elsewhere in this same file. If it is, do not translate it: output only the line "=== PAGE n | HINDI DUPLICATE ===" for that page and nothing else. If the Hindi is the only copy of that content, translate it faithfully into English and add nothing that is not in the original.
4. Keep clause numbers, brackets and amendment markers exactly as printed, for example 103[4. (1) ... or (a), (ii).
5. Leave out page headers, footers, watermarks and page numbers.
6. For tables, write one row per line with the cells separated by " | ".
7. Start every page with one line in exactly this form, using the page number within this file:
=== PAGE 1 | ORIGINAL ===
for a page you translated from Hindi:
=== PAGE 1 | TRANSLATED FROM HINDI ===
or, for a Hindi page that only repeats English elsewhere in the file:
=== PAGE 1 | HINDI DUPLICATE ===
8. Output only the transcription. No introduction, no comments, no code fences."""

PAGE_MARKER = re.compile(
    r"^=== PAGE (\d+) \| (ORIGINAL|TRANSLATED FROM HINDI|HINDI DUPLICATE) ===\s*$",
    re.M)

USAGE = Counter()   # tokens used by this run, as reported by the service

GROUPS = {"empty_no_text_layer": "no text layer (scanned)",
          "low_quality_text": "garbled text (bad font or Hindi)",
          "error": "extraction error"}


def say(*a):
    try:
        print(*a, flush=True)
    except Exception:
        print(" ".join(str(x) for x in a).encode("ascii", "replace").decode("ascii"),
              flush=True)


# ---------------------------------------------------------------- selection
def group_of(status):
    for prefix, name in GROUPS.items():
        if status.startswith(prefix):
            return prefix
    return None


def inside_downloads(path):
    root = os.path.abspath(ALLOWED_DIR) + os.sep
    return os.path.abspath(path).startswith(root)


def candidates(include_errors=False):
    """Documents extraction failed on, as (doc, status). Skips anything not
    in the downloads folder, which keeps this tool off private files."""
    docs = {d["local_path"]: d for d in load_downloaded_docs()}
    out, refused = [], []
    for path, row in load_extract_log().items():
        status = row.get("status", "")
        kind = group_of(status)
        if kind is None or (kind == "error" and not include_errors):
            continue
        if path not in docs or not os.path.exists(path):
            continue
        if not inside_downloads(path):
            refused.append(path)
            continue
        out.append((docs[path], status))
    return out, refused


def load_ocr_log():
    done = {}
    if os.path.exists(OCR_LOG):
        with open(OCR_LOG, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done[row["local_path"]] = row
    return done


def append_ocr_log(row):
    exists = os.path.exists(OCR_LOG)
    with open(OCR_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OCR_LOG_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in OCR_LOG_FIELDS})


def page_count(path):
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return len(pdf.pages)
    except Exception:
        return None


# ---------------------------------------------------------------- plan
def plan(include_errors=False):
    cands, refused = candidates(include_errors)
    log = load_extract_log()
    counts = Counter(group_of(r.get("status", "")) or "done/other" for r in log.values())
    say("Extraction results in your corpus:")
    say(f"  read fine                          {counts.get('done/other', 0):>6,}")
    for prefix, name in GROUPS.items():
        say(f"  {name:<34} {counts.get(prefix, 0):>6,}")
    ocr = load_ocr_log()
    todo = [(d, s) for d, s in cands if ocr.get(d["local_path"], {}).get("status") != "done"]

    pages = sizes = 0
    unknown = 0
    for d, _s in todo:
        n = page_count(d["local_path"])
        if n is None:
            unknown += 1
        else:
            pages += n
        sizes += os.path.getsize(d["local_path"])
    say("")
    say(f"To recover: {len(todo)} documents, {pages:,} pages, {sizes / 1e6:.1f} MB"
        + (f"  ({unknown} with an unreadable page count)" if unknown else ""))
    if include_errors is False and counts.get("error"):
        say(f"  ({counts['error']} extraction errors left out; add --include-errors)")
    if refused:
        say(f"  {len(refused)} files outside '{ALLOWED_DIR}' were refused.")
    for d, s in todo[:12]:
        say(f"  - {' '.join((d.get('title') or d['local_path']).split())[:70]}  [{group_of(s)}]")
    if len(todo) > 12:
        say(f"  ... and {len(todo) - 12} more")
    say("")
    say("Nothing was sent anywhere. Use the page count with Google's current")
    say("pricing page to estimate the cost, then try three documents first:")
    say("    set GEMINI_API_KEY=...")
    say("    python sebi_ocr_gemini.py --list-models")
    say("    python sebi_ocr_gemini.py --model <id> --limit 3 --go")
    return todo


# ---------------------------------------------------------------- the model
def make_client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        say("No API key found. In this Command Prompt window run:")
        say("    set GEMINI_API_KEY=your-key")
        say("The key stays in this window only; do not put it in a file.")
        return None
    try:
        from google import genai
    except ImportError:
        say("The Google library is not installed. Run:  pip install google-genai")
        return None
    return genai.Client(api_key=key)


def default_part(data):
    from google.genai import types
    return types.Part.from_bytes(data=data, mime_type="application/pdf")


def pdf_batches(path, batch_pages=BATCH_PAGES, limit=INLINE_LIMIT_BYTES):
    """Split a PDF into pieces of at most batch_pages pages, each under the
    upload limit (a piece that is too large is halved). Returns a list of
    (first_page_index, pdf_bytes)."""
    import pypdfium2 as pdfium
    src = pdfium.PdfDocument(path)
    n = len(src)
    if n <= batch_pages:
        data = open(path, "rb").read()
        if len(data) <= limit:
            src.close()
            return [(0, data)]

    def piece(a, b):
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, list(range(a, b)))
        buf = io.BytesIO()
        dst.save(buf)
        dst.close()
        return buf.getvalue()

    out = []

    def add(a, b):
        data = piece(a, b)
        if len(data) > limit and b - a > 1:
            mid = (a + b) // 2
            add(a, mid)
            add(mid, b)
        elif len(data) > limit:
            raise RuntimeError(f"page {a + 1} alone is larger than the upload limit")
        else:
            out.append((a, data))

    for start in range(0, n, batch_pages):
        add(start, min(start + batch_pages, n))
    src.close()
    return out


def note_usage(resp):
    """Add a response's token counts to the run total. Cost is charged per
    token, and a model that 'thinks' before answering charges for those
    tokens too, so the real figures matter more than any estimate."""
    um = getattr(resp, "usage_metadata", None)
    if um is None:
        return
    for key, attr in (("in", "prompt_token_count"),
                      ("out", "candidates_token_count"),
                      ("thinking", "thoughts_token_count")):
        v = getattr(um, attr, None)
        if isinstance(v, int):
            USAGE[key] += v


def error_kind(e):
    """'key' for a rejected or expired key, 'quota' for a usage limit, else
    None. These are not the document's fault, so they are not logged against
    it, and a bad key is never worth retrying."""
    t = str(e).lower()
    if any(k in t for k in ("api key not valid", "api_key_invalid", "invalid api key",
                            "api key expired", "key expired", "permission_denied",
                            "unauthenticated")):
        return "key"
    # A model that is listed can still refuse this key (for instance an older
    # model closed to some accounts). Every document would fail the same way.
    if any(k in t for k in ("not_found", "no longer available", "is not found",
                            "not supported for generatecontent")):
        return "model"
    if any(k in t for k in ("503", "unavailable", "overloaded", "high demand")):
        return "busy"
    if any(k in t for k in ("resource_exhausted", "quota", "rate limit")):
        return "quota"
    return None


def quota_wait(e):
    """Seconds worth waiting after a usage-limit error, or None if the limit
    looks like a daily one, where waiting a minute will not help.

    Google's message usually carries 'Please retry in 49.9s' and names the
    limit that was hit (per minute, per day). Without a hint, wait a minute."""
    low = " ".join(str(e).lower().split())
    if "perday" in low.replace(" ", "") or "per day" in low or "daily" in low:
        return None
    m = (re.search(r"retry in ([0-9.]+)\s*s", low)
         or re.search(r"retrydelay['\"]?:\s*['\"]?([0-9.]+)s", low))
    delay = float(m.group(1)) if m else 60.0
    return min(max(delay, 15.0) + 3.0, 120.0)


def quota_summary(e):
    """The useful part of a usage-limit message: which limit, how big, which
    model. Falls back to the start of the message if it is in another shape."""
    t = " ".join(str(e).split())
    metric = re.search(r"metric:\s*(\S+?)[,\s].*?limit:\s*(\d+)", t, re.I)
    model = re.search(r"model:\s*([\w.\-]+)", t, re.I)
    qid = re.search(r"quotaId['\"]?:\s*['\"]([\w\-]+)", t)
    parts = []
    if metric:
        parts.append(f"{metric.group(1).split('/')[-1]}, limit {metric.group(2)}")
    if model:
        parts.append(f"model {model.group(1)}")
    if qid:
        parts.append(qid.group(1))
    return "; ".join(parts) if parts else t[:360]


def why_empty(resp):
    """Why a reply had no text: blocked, or stopped for some reason."""
    bits = []
    try:
        cands = getattr(resp, "candidates", None) or []
        if cands:
            fr = getattr(cands[0], "finish_reason", None)
            if fr:
                bits.append(f"finish reason: {getattr(fr, 'name', fr)}")
        pf = getattr(resp, "prompt_feedback", None)
        br = getattr(pf, "block_reason", None) if pf else None
        if br:
            bits.append(f"blocked: {getattr(br, 'name', br)}")
    except Exception:
        pass
    return "; ".join(bits) or "no reason given"


def check_key(client):
    """A cheap call that costs nothing and sends no document. Tells the user
    straight away if the key is dead, rather than failing on every file."""
    try:
        for _ in client.models.list():
            break
        return True
    except Exception as e:
        say("Google rejected this key:")
        say("  " + " ".join(str(e).split())[:200])
        say("It may be expired, deleted, restricted, or not a Gemini key (a")
        say("Gemini key starts with AIza). Check it on the API keys page in")
        say("Google AI Studio, or create a new one.")
        return False


def ask(client, model, data, part_factory, retries=3):
    last = None
    seen = []                  # each distinct trouble, so a later error cannot hide an earlier one
    attempt = quota_waits = 0

    def fail():
        short = " ".join(str(last).split())
        extra = [x for x in seen if x[:60] != short[:60]]
        raise RuntimeError(str(last) + (" | also seen: " + "; ".join(extra) if extra else ""))

    while attempt < retries:
        try:
            resp = client.models.generate_content(
                model=model, contents=[part_factory(data), PROMPT])
            note_usage(resp)
            text = getattr(resp, "text", None)
            if not text:
                raise RuntimeError(f"the model returned no text "
                                   f"({why_empty(resp)})")
            return text
        except Exception as e:
            last = e
            note = " ".join(str(e).split())[:90]
            if note[:60] not in [x[:60] for x in seen]:
                seen.append(note)
            kind = error_kind(e)
            if kind in ("key", "model"):
                break          # retrying cannot help
            if kind == "quota":
                wait = quota_wait(e)
                if wait is None or quota_waits >= 3:
                    break      # a daily limit, or still limited after waiting
                quota_waits += 1
                say(f"    usage limit reached; waiting {int(wait)}s, then trying again")
                time.sleep(wait)
                continue       # waiting out a limit does not use up an attempt
            attempt += 1
            if attempt < retries:
                time.sleep(10 * attempt if kind == "busy" else 2 ** (attempt - 1) * 2)
    fail()


# ---------------------------------------------------------------- parsing
def parse_pages(raw, offset=0):
    """(page_number, translated, text) for each page the model marked."""
    marks = list(PAGE_MARKER.finditer(raw))
    if not marks:
        text = raw.strip()
        return [(None, False, text)] if text else []
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        if m.group(2) == "HINDI DUPLICATE":
            continue            # the English copy is already in the output
        body = raw[m.end():end].strip()
        if body:
            out.append((int(m.group(1)) + offset, m.group(2).startswith("TRANSLATED"), body))
    return out


def segments(pages):
    """Join consecutive pages that share a translated flag."""
    out = []
    for _n, translated, text in pages:
        if out and out[-1][0] == translated:
            out[-1][1] += "\n\n" + text
        else:
            out.append([translated, text])
    return out


def build_records(doc, pages, model=""):
    doc_id = os.path.splitext(os.path.basename(doc["local_path"]))[0]
    any_translated = any(t for _n, t, _x in pages)
    note = "OCR; parts machine-translated from Hindi" if any_translated else "OCR"
    title = f"{(doc.get('title') or '').strip()} [{note}]".strip()
    records, i = [], 0
    for translated, text in segments(pages):
        for chunk in split_into_chunks(text, MAX_CHUNK_CHARS):
            records.append({
                "chunk_id": f"{doc_id}_chunk{i}", "document_id": doc_id,
                "chunk_index": i, "category": doc.get("category", ""),
                "title": title, "date": doc.get("date", ""),
                "circular_no": doc.get("circular_no", ""),
                "source_url": doc.get("detail_url", ""), "text": chunk,
                "ocr": "gemini", "ocr_model": model,
                "machine_translated": translated,
            })
            i += 1
    return records


def recover(client, model, doc, part_factory, batch_pages=BATCH_PAGES):
    """Returns ('done', records, pages) or ('rejected', reason, pages)."""
    path = doc["local_path"]
    n_pages = page_count(path) or 0
    all_pages, marked = [], 0
    for start, data in pdf_batches(path, batch_pages):
        raw = ask(client, model, data, part_factory)
        marked += len(PAGE_MARKER.findall(raw))
        all_pages.extend(parse_pages(raw, offset=start))
    text = "\n".join(t for _n, _tr, t in all_pages)
    if len(text) < 200:
        return "rejected", "almost no text came back", n_pages
    if marked and n_pages:
        # Skipped Hindi duplicates still count as pages the model accounted
        # for. Far fewer pages than the file has means the answer was cut off.
        if marked < n_pages * 0.5:
            return "rejected", (f"covers only {marked} of {n_pages} pages; "
                                f"possibly cut off"), n_pages
        per_page = len(text) / max(len(all_pages), 1)
    else:
        per_page = len(text) / n_pages if n_pages else MIN_CHARS_PER_PAGE
    if per_page < MIN_CHARS_PER_PAGE:
        return "rejected", (f"only {int(per_page)} characters per page; "
                            f"probably incomplete"), n_pages
    ratio = readable_ratio(text)
    if ratio < MIN_READABLE:
        return "rejected", f"output is only {ratio:.0%} readable English", n_pages
    return "done", build_records(doc, all_pages, model), n_pages


# ---------------------------------------------------------------- commands
def run(args, client, part_factory):
    todo, _ = candidates(args.include_errors)
    ocr = load_ocr_log()
    skip = {"done", "rejected"} if not args.retry else {"done"}
    todo = [(d, s) for d, s in todo if ocr.get(d["local_path"], {}).get("status") not in skip]
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        say("Nothing to do.")
        return
    USAGE.clear()
    models_shown = ", then ".join(m.strip() for m in args.model.split(",") if m.strip())
    say(f"Sending {len(todo)} public SEBI documents to Gemini ({models_shown}).")
    say("(Public documents only. Never use this tool on a company's filing.)\n")
    try:
        _send(args, client, part_factory, todo)
    finally:
        if USAGE:
            extra = f", {USAGE['thinking']:,} thinking" if USAGE["thinking"] else ""
            say(f"\nTokens used this run: {USAGE['in']:,} in, {USAGE['out']:,} out{extra}.")
            say("Multiply by the model's per-million-token prices on Google's pricing")
            say("page to get the cost, then divide by the pages sent for a cost per page.")


class _Failed(Exception):
    """Every usable model failed for one document."""

    def __init__(self, last):
        super().__init__(str(last))
        self.last = last


def describe_dead(kind, e):
    if kind == "model":
        return "not available to this key: " + " ".join(str(e).split())[:160]
    if kind == "quota":
        return "DAILY limit used up (" + quota_summary(e) + ")"
    return kind


def try_models(client, models, doc, part_factory, dead, strikes, announce,
               batch_pages=BATCH_PAGES):
    """Try the models in order for one document.

    A model that is unavailable to this key, or over its daily limit, is set
    aside at once. A model that is busy is only counted against when another
    model then succeeds on the same document, because only then is the model
    the difference. If every model fails on a document, the document is the
    likelier cause, and no model is blamed. Two such strikes in a row set a
    model aside, so a crowded model does not cost half a minute per document."""
    last = None
    failed_here = []
    for m in models:
        if m in dead:
            continue
        try:
            status, payload, pages = recover(client, m, doc, part_factory, batch_pages)
        except Exception as e:
            kind = error_kind(e)
            if kind == "key":
                raise
            last = e
            if kind == "model" or (kind == "quota" and quota_wait(e) is None):
                dead[m] = describe_dead(kind, e)
                announce(f"    {m}: {dead[m].split(' (')[0].split(':')[0]}; "
                         f"setting it aside for the rest of this run")
            else:
                failed_here.append(m)
            continue
        strikes[m] = 0
        for f in failed_here:
            strikes[f] = strikes.get(f, 0) + 1
            if strikes[f] >= 2 and f not in dead:
                dead[f] = "busy while another model worked; set aside for this run"
                announce(f"    {f}: busy twice while another model worked; "
                         f"setting it aside for the rest of this run")
        return m, status, payload, pages
    raise _Failed(last)


def stop_no_model(models, dead):
    say("\nStopped: no usable model is left.")
    for m in models:
        say(f"  {m:<30} {dead.get(m, 'ok')}")
    say("Nothing is lost, and a refused request should not be billed. Run the")
    say("same command later (finished documents are skipped), or give several")
    say("models in order, for example:")
    say("    --model gemini-3.6-flash,gemini-3.8-flash")
    say("See which work right now with:  python sebi_ocr_gemini.py --probe")
    say("Turning on billing for the key lifts the daily limits.")


def _send(args, client, part_factory, todo):
    models = [m.strip() for m in args.model.split(",") if m.strip()]
    dead, strikes = {}, {}
    ok = bad = fail_streak = 0
    for i, (doc, _status) in enumerate(todo, 1):
        path = doc["local_path"]
        label = ' '.join((doc.get('title') or path).split())[:60]
        if all(m in dead for m in models):
            return stop_no_model(models, dead)
        try:
            used, status, payload, pages = try_models(
                client, models, doc, part_factory, dead, strikes, say,
                args.batch_pages)
        except Exception as e:
            err = e.last if isinstance(e, _Failed) else e
            if error_kind(err) == "key":
                say("\nStopped: Google rejected the key. Nothing was lost.")
                return
            # A capped or unavailable model is not the document's fault; a busy
            # service or a bad reply is, so it is recorded and retried next run.
            kind = error_kind(err)
            permanent = kind == "model" or (kind == "quota" and quota_wait(err) is None)
            if not permanent:
                append_ocr_log({"local_path": path, "status": "error", "note": str(err)[:300]})
                say(f"  [{i}/{len(todo)}] ERROR    {label}: {str(err)[:240]}")
                bad += 1
                fail_streak += 1
            if all(m in dead for m in models):
                return stop_no_model(models, dead)
            if fail_streak >= 3:
                say("\nStopped: three documents in a row failed on every model.")
                say("Either Google is struggling right now, or these documents are")
                say("too heavy for one request. Nothing is lost; failed documents")
                say("are retried next time. Try smaller requests:")
                say("    python sebi_ocr_gemini.py --model <your models> --batch-pages 3 --go")
                return
            continue
        fail_streak = 0
        if status == "done":
            with open(OCR_CHUNKS_FILE, "a", encoding="utf-8") as f:
                for r in payload:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            append_ocr_log({"local_path": path, "status": "done",
                            "chunks": len(payload), "pages": pages, "note": used})
            say(f"  [{i}/{len(todo)}] done     {label}  ({len(payload)} chunks) [{used}]")
            ok += 1
        else:
            append_ocr_log({"local_path": path, "status": "rejected",
                            "pages": pages, "note": payload})
            say(f"  [{i}/{len(todo)}] REJECTED {label}: {payload} [{used}]")
            bad += 1
        time.sleep(args.pause)
    say(f"\n{ok} recovered, {bad} not. Read samples before merging:")
    say("    python sebi_ocr_gemini.py --review")
    return ok, bad


def review(n_chars=320):
    if not os.path.exists(OCR_CHUNKS_FILE):
        say("No recovered text yet.")
        return
    first, first_tr, counts, translated = {}, {}, Counter(), Counter()
    with open(OCR_CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            d = r["document_id"]
            counts[d] += 1
            first.setdefault(d, r)
            if r.get("machine_translated"):
                translated[d] += 1
                first_tr.setdefault(d, r)
    say(f"{len(first)} recovered documents. Read each opening, and check the")
    say("translated ones with particular care.\n")
    for d, r in first.items():
        say("=" * 72)
        say(f"{r['title'][:100]}")
        say(f"file: {d}.pdf   |   {counts[d]} chunks, {translated[d]} machine-translated")
        say("-" * 72)
        say(" ".join(r["text"].split())[:n_chars])
        if d in first_tr:
            say("")
            say(">>> first machine-translated passage (compare with the Hindi):")
            say(" ".join(first_tr[d]["text"].split())[:n_chars + 120])
    say("=" * 72)
    say("If these read correctly:  python sebi_ocr_gemini.py --merge")


def merge():
    if not os.path.exists(OCR_CHUNKS_FILE):
        say("Nothing to merge.")
        return
    have = set()
    if os.path.exists(CHUNKS_FILE):
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    have.add(json.loads(line)["chunk_id"])
                except (ValueError, KeyError):
                    pass
        shutil.copyfile(CHUNKS_FILE, CHUNKS_FILE + ".bak")
    added = skipped = 0
    with open(OCR_CHUNKS_FILE, encoding="utf-8") as src, \
            open(CHUNKS_FILE, "a", encoding="utf-8") as dst:
        for line in src:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["chunk_id"] in have:
                skipped += 1
                continue
            have.add(r["chunk_id"])
            dst.write(json.dumps(r, ensure_ascii=False) + "\n")
            added += 1
    say(f"Added {added} chunks to {CHUNKS_FILE}"
        + (f" ({skipped} already there)" if skipped else "")
        + f". A backup is in {CHUNKS_FILE}.bak")
    if os.path.exists(BM25_CACHE):
        os.remove(BM25_CACHE)
        say(f"Removed {BM25_CACHE}; the keyword index rebuilds itself on the next search.")
    say("\nNow add the new chunks to the search index. This does NOT rebuild")
    say("the whole index; it only embeds chunks that are not in it yet:")
    say("    python sebi_build_index.py")
    say("Then re-run  python sebi_eval_retrieval.py --verbose  and check the")
    say("scores have not dropped.")


def plain_text_models(client):
    skip = ("tts", "image", "audio", "live", "omni", "embedding", "customtools",
            "native", "preview", "latest", "pro")
    names = set()
    for m in client.models.list():
        n = (getattr(m, "name", "") or "").replace("models/", "")
        if "gemini" in n and "flash" in n and not any(k in n for k in skip):
            names.add(n)
    return sorted(names)


def probe(client, models):
    """Test models with one tiny text request each (no document sent), so you
    can see which one has room and works for this key."""
    if not check_key(client):
        return
    models = models or plain_text_models(client)
    say(f"Testing {len(models)} models with one tiny text request each (this uses")
    say("one request per model from that model's allowance):\n")
    for m in models:
        try:
            client.models.generate_content(model=m, contents="Reply with the single word: ok")
            note = "OK, usable"
        except Exception as e:
            kind = error_kind(e)
            if kind == "key":
                say("  The key was rejected; stopping.")
                return
            if kind == "model":
                note = "not available to this key"
            elif kind == "busy":
                note = "busy right now; try again later"
            elif kind == "quota":
                wait = quota_wait(e)
                note = (f"rate limited for now; wait about {int(wait)}s" if wait
                        else "DAILY limit used up (" + quota_summary(e) + ")")
            else:
                note = " ".join(str(e).split())[:110]
        say(f"  {m:<32} {note}")
    say("\nUse one marked OK:  python sebi_ocr_gemini.py --model <id> --go")


def list_models(client):
    if not check_key(client):
        return
    not_for_text = ("tts", "image", "audio", "live", "omni", "embedding",
                    "customtools", "native")
    names = []
    for m in client.models.list():
        n = (getattr(m, "name", "") or "").replace("models/", "")
        if ("gemini" in n and ("flash" in n or "pro" in n)
                and not any(k in n for k in not_for_text)):
            names.append(n)
    say("Text models your key can use. For a result you will report, pin a")
    say("plain version name, not a preview or a -latest alias.\n")
    for n in sorted(set(names)):
        note = ("   (preview: may change or disappear)" if "preview" in n else
                "   (alias: silently moves to newer models)" if "latest" in n else "")
        say(f"  {n}{note}")


def main(argv=None, client=None, part_factory=None):
    ap = argparse.ArgumentParser(description="Recover unreadable SEBI documents.")
    ap.add_argument("--model", help="Gemini model id from --list-models. Give several, "
                    "separated by commas, to have the next one tried when a model is "
                    "busy, over its daily limit, or unavailable.")
    ap.add_argument("--go", action="store_true", help="Actually send documents.")
    ap.add_argument("--limit", type=int, default=0, help="Send at most N documents.")
    ap.add_argument("--batch-pages", type=int, default=BATCH_PAGES,
                    help=f"Pages per request (default {BATCH_PAGES}). Smaller "
                         f"requests suit dense or heavy documents; the total cost is "
                         f"the same, but it uses more requests.")
    ap.add_argument("--pause", type=float, default=1.0, help="Seconds between documents.")
    ap.add_argument("--include-errors", action="store_true")
    ap.add_argument("--retry", action="store_true", help="Retry documents rejected before.")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--probe", nargs="*", metavar="MODEL",
                    help="Test models with one tiny request each. With no names, "
                         "tests every plain flash model your key lists.")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args(argv)

    if args.review:
        return review()
    if args.merge:
        return merge()
    if args.list_models:
        client = client or make_client()
        return list_models(client) if client else None
    if args.probe is not None:
        client = client or make_client()
        return probe(client, args.probe) if client else None
    if not args.go:
        return plan(args.include_errors)
    if not args.model:
        say("Choose a model with --model. See the choices with --list-models.")
        return
    client = client or make_client()
    if client is None or not check_key(client):
        return
    return run(args, client, part_factory or default_part)


if __name__ == "__main__":
    main()
