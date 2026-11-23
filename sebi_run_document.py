"""
sebi_run_document.py
====================
Run a whole filing end to end: parse it into clauses, analyse each one
against SEBI regulations, and save the findings.

    document -> clauses -> (retrieve -> judge -> verify) per clause -> report

RESUMABILITY (design doc §4.2):
  A 40-clause document takes roughly ten minutes at ~13s per clause. If
  the laptop sleeps or the process is killed at clause 22, the 22
  findings already produced must not be lost. So each finding is written
  to disk as it is produced, one row at a time, never held in memory
  until the end. On restart the run picks up at the first clause without
  a finding — the same pattern already proven in the scraper's download
  log and the extractor's progress file.

WHY SQLITE:
  Design doc §5. A single file, no server process to run alongside Ollama
  and the retrieval models, and atomic writes so a finding and the
  progress marker cannot get out of step if the process dies mid-write.

USAGE:
    python sebi_run_document.py filing.pdf
    python sebi_run_document.py filing.pdf --model qwen2.5:3b
    python sebi_run_document.py filing.pdf --resume        # continue a run
    python sebi_run_document.py --report <analysis_id>     # print findings
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import textwrap
import time
from datetime import datetime, timezone

from sebi_analyze import OLLAMA_NOT_RUNNING, analyze_clause, model_unreachable, ollama_up
from sebi_config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, RERANK_MODEL
from sebi_parse_document import parse_document
from sebi_retriever import BM25Index, HybridRetriever

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DB_PATH = "regsentinel.db"
DEFAULT_MODEL = "qwen2.5:7b"


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text, flush=True)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    filename     TEXT NOT NULL,
    uploaded_at  TEXT NOT NULL,
    clause_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS clauses (
    document_id  TEXT NOT NULL,
    clause_index INTEGER NOT NULL,
    text         TEXT NOT NULL,
    page         INTEGER,
    marker       TEXT,
    PRIMARY KEY (document_id, clause_index)
);

CREATE TABLE IF NOT EXISTS analyses (
    id                    TEXT PRIMARY KEY,
    document_id           TEXT NOT NULL,
    model                 TEXT NOT NULL,
    status                TEXT NOT NULL,   -- running | done | failed
    last_completed_clause INTEGER NOT NULL DEFAULT -1,
    started_at            TEXT NOT NULL,
    completed_at          TEXT
);

CREATE TABLE IF NOT EXISTS findings (
    analysis_id      TEXT NOT NULL,
    clause_index     INTEGER NOT NULL,
    clause_text      TEXT NOT NULL,
    status           TEXT NOT NULL,
    severity         TEXT NOT NULL,
    explanation      TEXT,
    suggested_fix    TEXT,
    cited_title      TEXT,
    cited_circular_no TEXT,
    cited_source_url TEXT,
    cited_text       TEXT,
    warnings         TEXT,
    PRIMARY KEY (analysis_id, clause_index)
);
"""


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def document_id_for(path: str) -> str:
    """Stable id from the file's contents, so re-running the same file
    resumes its existing analysis rather than starting a duplicate."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return f"doc_{h.hexdigest()[:16]}"


def save_finding(conn, analysis_id: str, clause_index: int, finding):
    """Write one finding and advance the resume marker in a single
    transaction.

    Both happen together or neither does. If they could diverge, a crash
    between the two writes would leave a finding that a resumed run
    re-does, or a marker claiming work that was never saved.
    """
    with conn:  # implicit transaction, committed or rolled back as a unit
        conn.execute(
            "INSERT OR REPLACE INTO findings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (analysis_id, clause_index, finding.clause, finding.status,
             finding.severity, finding.explanation, finding.suggested_fix,
             finding.cited_title, finding.cited_circular_no,
             finding.cited_source_url, finding.cited_text,
             json.dumps(finding.warnings)),
        )
        conn.execute(
            "UPDATE analyses SET last_completed_clause = ? WHERE id = ?",
            (clause_index, analysis_id),
        )


# ------------------------------------------------------------------ running

def load_retriever():
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    built_with = (collection.metadata or {}).get("embed_model")
    if built_with and built_with != EMBED_MODEL:
        raise RuntimeError(
            f"Index built with '{built_with}' but config says '{EMBED_MODEL}'. "
            f"Rebuild with: python sebi_build_index.py --reset"
        )

    embedder = SentenceTransformer(EMBED_MODEL)
    try:
        reranker = CrossEncoder(RERANK_MODEL)
    except Exception:
        reranker = None
    try:
        bm25 = BM25Index.load_or_build(quiet=True)
    except Exception:
        bm25 = None

    return collection, HybridRetriever(collection, embedder,
                                       bm25=bm25, reranker=reranker)


def run(path: str, model: str, resume: bool, top_k: int, scope: str | None = None):
    # A stopped Ollama used to be found out only after every clause had been
    # "judged" by a model that was never asked, and the empty results were saved
    # as a finished check. Ask first.
    if not ollama_up():
        safe_print(OLLAMA_NOT_RUNNING)
        return
    conn = connect()

    # A scope changes what the model is shown, so a scoped run is a different
    # kind of run. It is recorded under "model@scope" so that --resume only
    # ever continues a run made with the same scope.
    exclusions = []
    model_key = model
    if scope:
        from sebi_scopes import get_exclusions
        exclusions = get_exclusions(scope)
        if exclusions:
            model_key = f"{model}@{scope}"

    safe_print(f"Parsing {path} ...")
    parsed = parse_document(path)
    for w in (parsed.warnings or []):
        safe_print(f"  WARNING: {w}")
    if not parsed.clauses:
        safe_print("No judgeable clauses found; nothing to analyse.")
        return

    safe_print(f"  {len(parsed.clauses)} clauses across {parsed.page_count} page(s)")
    if getattr(parsed, "merged_items", 0):
        safe_print(f"  merged {parsed.merged_items} list items into their "
                   f"parent clauses")
    if parsed.dropped:
        dropped = ", ".join(f"{n} {why}" for why, n in parsed.dropped.items())
        safe_print(f"  dropped: {dropped}")

    if exclusions:
        safe_print(f"  scope: {scope} (regulations for other kinds of entity "
                   f"are skipped)")

    doc_id = document_id_for(path)
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?)",
            (doc_id, os.path.basename(path), now(), len(parsed.clauses)),
        )
        for c in parsed.clauses:
            conn.execute("INSERT OR REPLACE INTO clauses VALUES (?,?,?,?,?)",
                         (doc_id, c.index, c.text, c.page, c.marker))

    # Find an interrupted run for this document and model, or start one.
    row = conn.execute(
        "SELECT id, last_completed_clause FROM analyses "
        "WHERE document_id = ? AND model = ? AND status != 'done' "
        "ORDER BY started_at DESC LIMIT 1",
        (doc_id, model_key),
    ).fetchone()

    if row and resume:
        analysis_id, last_done = row
        start_at = last_done + 1
        safe_print(f"\nResuming {analysis_id} at clause {start_at} "
                   f"({last_done + 1} already done).")
    else:
        # Named from the clock to the second. Two runs started in the same
        # second would collide on the primary key, so a clash gets a suffix.
        analysis_id = f"job_{int(time.time())}"
        n = 2
        while conn.execute("SELECT 1 FROM analyses WHERE id = ?",
                           (analysis_id,)).fetchone():
            analysis_id = f"job_{int(time.time())}_{n}"
            n += 1
        start_at = 0
        with conn:
            conn.execute("INSERT INTO analyses VALUES (?,?,?,?,?,?,?)",
                         (analysis_id, doc_id, model_key, "running", -1, now(), None))
        if row and not resume:
            safe_print("\n(an unfinished run exists; use --resume to continue it)")

    if start_at >= len(parsed.clauses):
        safe_print("Already complete.")
        return

    safe_print("Loading retrieval models ...")
    try:
        _collection, retriever = load_retriever()
    except Exception as e:
        safe_print(f"Cannot start: {e}")
        return

    total = len(parsed.clauses)
    safe_print(f"\nAnalysing clauses {start_at}-{total - 1} with {model} ...\n")
    started = time.time()

    try:
        for c in parsed.clauses[start_at:]:
            finding, _docs, _metas = analyze_clause(
                c.text, retriever, model, top_k,
                exclude_titles=exclusions or None)
            if model_unreachable(finding):
                time.sleep(3)                       # one retry, in case it was a blip
                finding, _docs, _metas = analyze_clause(
                    c.text, retriever, model, top_k,
                    exclude_titles=exclusions or None)
                if model_unreachable(finding):
                    # Do not save an empty verdict as if it were a result. The
                    # run stays resumable from this very clause.
                    saved = conn.execute(
                        "SELECT last_completed_clause FROM analyses WHERE id = ?",
                        (analysis_id,)).fetchone()[0] + 1
                    again = f"python sebi_run_document.py {path} --resume"
                    if scope:
                        again += f" --scope {scope}"
                    safe_print(f"\nStopped: the local model stopped answering at clause {c.index}.")
                    safe_print(f"{saved} findings were saved; nothing was saved for this clause.")
                    safe_print("Start Ollama (see  ollama list), then continue with:")
                    safe_print(f"    {again}")
                    return
            save_finding(conn, analysis_id, c.index, finding)

            flag = {"NON_COMPLIANT": "!!", "NEEDS_REVIEW": " ?",
                    "COMPLIANT": " .", "NOT_APPLICABLE": " -"}.get(finding.status, " ?")
            safe_print(f"  [{c.index + 1}/{total}]{flag} {finding.status:<15} "
                       f"{c.text[:44]}")
    except KeyboardInterrupt:
        # The findings so far are already on disk; say so rather than
        # letting the user assume the work was lost.
        done = conn.execute(
            "SELECT last_completed_clause FROM analyses WHERE id = ?",
            (analysis_id,)).fetchone()[0]
        safe_print(f"\nStopped. {done + 1} findings saved.")
        safe_print(f"Resume with:  python sebi_run_document.py {path} --resume")
        return

    with conn:
        conn.execute("UPDATE analyses SET status='done', completed_at=? WHERE id=?",
                     (now(), analysis_id))

    elapsed = time.time() - started
    safe_print(f"\nDone in {elapsed:.0f}s ({elapsed / max(total - start_at, 1):.1f}s per clause).")
    print_report(conn, analysis_id)


# ------------------------------------------------------------------ report

def print_report(conn, analysis_id: str):
    rows = conn.execute(
        "SELECT clause_index, clause_text, status, severity, explanation, "
        "suggested_fix, cited_title, cited_circular_no, cited_source_url, "
        "cited_text, warnings FROM findings WHERE analysis_id = ? "
        "ORDER BY clause_index", (analysis_id,)).fetchall()

    if not rows:
        safe_print(f"No findings for {analysis_id}.")
        return

    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1

    safe_print(f"\n{'=' * 72}")
    safe_print(f"REPORT  {analysis_id}   ({len(rows)} clauses)")
    safe_print(f"{'=' * 72}")
    for status in ("NON_COMPLIANT", "NEEDS_REVIEW", "COMPLIANT", "NOT_APPLICABLE"):
        if counts.get(status):
            safe_print(f"  {status:<16} {counts[status]}")

    # Only the findings that need a human are printed in full. A reviewer
    # opening this wants the problems, not a list of everything that was
    # fine — and design doc §1 is explicit that this flags candidates for
    # human review rather than replacing judgement.
    attention = [r for r in rows if r[2] in ("NON_COMPLIANT", "NEEDS_REVIEW")]
    if not attention:
        safe_print("\nNothing flagged for review.")
        return

    safe_print(f"\n{'-' * 72}")
    safe_print(f"NEEDS ATTENTION  ({len(attention)})")
    safe_print(f"{'-' * 72}")

    for (idx, clause, status, severity, expl, fix,
         title, circ, url, cited, warns) in attention:
        # A finding with no verified citation is the model's opinion only:
        # nothing retrieved supports it. Say so in the header, before the
        # reader reaches the explanation, because an unsupported sentence
        # like "the 60-day deadline in the regulations" reads as fact.
        unverified = "" if cited else "  [UNVERIFIED]"
        _w = json.loads(warns or "[]")
        figures = "  [FIGURES DIFFER]" if any(w.startswith("Figure check:") for w in _w) else ""
        if any(w.startswith("No rule found:") for w in _w):
            figures += "  [NO RULE FOUND]"
        elif any(w.startswith("Weak match:") for w in _w):
            figures += "  [WEAK MATCH]"
        safe_print(f"\n[clause {idx}]  {status}"
                   + (f"  (severity {severity})" if severity != "NONE" else "")
                   + unverified + figures)
        for line in textwrap.wrap(clause, width=70)[:4]:
            safe_print(f"  {line}")
        if expl:
            safe_print("")
            for line in textwrap.wrap(expl, width=70):
                safe_print(f"  {line}")
        if fix:
            safe_print(f"\n  Fix: {fix[:200]}")
        if cited:
            safe_print(f"\n  Cited: {title}")
            if circ:
                safe_print(f"         {circ}")
            if url:
                safe_print(f"         {url[:66]}")
            for line in textwrap.wrap(cited, width=66)[:6]:
                safe_print(f"    | {line}")
        else:
            safe_print("\n  !! UNVERIFIED: no retrieved regulation text supports this.")
            safe_print("     The explanation and fix are the model's opinion, not a")
            safe_print("     statement of what SEBI requires. Check before relying on it.")
        for w in json.loads(warns or "[]"):
            if w.startswith(("Figure check:", "No rule found:", "Weak match:")):  # read whole
                for k, line in enumerate(textwrap.wrap(w, width=66)):
                    safe_print(("  ! " if k == 0 else "    ") + line)
            else:
                safe_print(f"  ! {w[:66]}")


def list_analyses(conn):
    rows = conn.execute(
        "SELECT a.id, d.filename, a.model, a.status, a.last_completed_clause, "
        "d.clause_count, a.started_at FROM analyses a "
        "JOIN documents d ON d.id = a.document_id ORDER BY a.started_at DESC"
    ).fetchall()
    if not rows:
        safe_print("No analyses yet.")
        return
    safe_print(f"{'id':<18} {'file':<26} {'model':<14} {'status':<8} progress")
    for aid, fn, model, status, done, total, _started in rows:
        safe_print(f"{aid:<18} {fn[:25]:<26} {model:<14} {status:<8} "
                   f"{done + 1}/{total}")


def main():
    ap = argparse.ArgumentParser(description="Analyse a filing against SEBI regulations.")
    ap.add_argument("path", nargs="?", help="PDF, DOCX or TXT to analyse.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--scope", default=None,
                    help="Filing type: skip regulations written for other kinds "
                         "of entity (see sebi_scopes.py). Try: listed_company")
    ap.add_argument("--resume", action="store_true",
                    help="Continue an interrupted run for this document.")
    ap.add_argument("--report", metavar="ANALYSIS_ID",
                    help="Print the findings of a past run.")
    ap.add_argument("--list", action="store_true", help="List past runs.")
    args = ap.parse_args()

    if args.list:
        list_analyses(connect())
        return
    if args.report:
        print_report(connect(), args.report)
        return
    if not args.path:
        safe_print("Give a file to analyse, or use --list / --report.")
        return
    if not os.path.exists(args.path):
        safe_print(f"File not found: {args.path}")
        return

    if args.scope:
        from sebi_scopes import get_exclusions
        try:
            get_exclusions(args.scope)
        except ValueError as e:
            safe_print(str(e))
            return

    run(args.path, args.model, args.resume, args.top_k, args.scope)


if __name__ == "__main__":
    main()
