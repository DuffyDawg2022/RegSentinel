"""
sebi_service.py
===============
The engine behind the upload page.

It accepts a filing, runs it through the same pipeline as
sebi_run_document.py in a background worker, and serves progress, findings,
reviewer feedback and exports. It contains no web code, so it can be tested
without a server.

DESIGN POINTS
  One worker, one job at a time. The language model and the search models
  share one machine, so running two analyses at once would only make both
  slower.

  The models load once, on the first job, and stay loaded.

  Resumable. Each finding is written as it is made (the same atomic write
  the command-line runner uses). If the server stops mid-document, the job
  stays "running" in the database and is picked up again at the next start,
  from the first clause without a finding.

  Nothing leaves the machine. The only network address contacted is the
  local Ollama server.

  Uploaded documents are confidential, so a check can be deleted: its
  findings, its clauses, its feedback and the uploaded file all go.

TABLES
  The existing tables (documents, clauses, analyses, findings) are used as
  they are. Two small tables are added, created only if missing:
    job_meta   the uploaded file's path, the scope and model for a job
    feedback   the reviewer's verdict on each finding
"""
import contextlib
import csv
import html
import io
import json
import os
import queue
import re
import sqlite3
import threading
import time

import sebi_run_document as rd
from sebi_analyze import analyze_clause, model_unreachable
from sebi_parse_document import parse_document
from sebi_scopes import get_exclusions

ALLOWED_EXT = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
FEEDBACK_LABELS = ("confirmed", "false_positive", "needs_review")
FEEDBACK_TEXT = {"confirmed": "Confirmed issue",
                 "false_positive": "False positive",
                 "needs_review": "Needs review"}
ATTENTION = ("NON_COMPLIANT", "NEEDS_REVIEW")
# Wording for a reader. NON_COMPLIANT is the model's judgement, not a legal
# finding, so it is shown as a possible violation.
PLAIN_LABEL = {"NON_COMPLIANT": "Possible violation",
               "NEEDS_REVIEW": "Needs review",
               "COMPLIANT": "No issue found",
               "NOT_APPLICABLE": "Not applicable"}
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}$")
OLLAMA_TAGS = "http://localhost:11434/api/tags"

EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_meta (
    analysis_id TEXT PRIMARY KEY,
    path        TEXT NOT NULL,
    scope       TEXT,
    model       TEXT NOT NULL,
    top_k       INTEGER NOT NULL DEFAULT 5,
    error       TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    analysis_id  TEXT NOT NULL,
    clause_index INTEGER NOT NULL,
    label        TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    PRIMARY KEY (analysis_id, clause_index)
);
"""


class ServiceError(Exception):
    """A problem the caller can understand, with an HTTP-style status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def ollama_reachable():
    from sebi_analyze import ollama_up
    return ollama_up()


def _csv_safe(value):
    """Stop a spreadsheet treating text from an uploaded document as a
    formula. Cells that start with = + - @ are prefixed with a quote."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


class AnalysisService:
    def __init__(self, db_path=rd.DB_PATH, upload_dir="uploads",
                 retriever_loader=None, analyzer=None, ollama_check=None):
        self.db_path = db_path
        self.upload_dir = upload_dir
        self._retriever_loader = retriever_loader or rd.load_retriever
        self._analyze = analyzer or analyze_clause
        self._ollama_check = ollama_check or ollama_reachable
        self._retriever = None
        self._retriever_lock = threading.Lock()
        # The search models are not built for two users at once. A search
        # waits for the clause being checked (about ten seconds at most).
        self._use_lock = threading.Lock()
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self._health_cache = (0.0, None)
        os.makedirs(upload_dir, exist_ok=True)
        with self._db() as conn:
            conn.executescript(rd.SCHEMA + EXTRA_SCHEMA)

    # ------------------------------------------------------------ plumbing
    @contextlib.contextmanager
    def _db(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            yield conn
        finally:
            conn.close()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True,
                                        name="regsentinel-worker")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=5)

    def resume_unfinished(self):
        """Queue jobs the last run left queued or running. Returns their ids.

        Only jobs made through this service are resumed, because only those
        record where the uploaded file is. Interrupted command-line runs have
        no stored path and are left alone."""
        with self._db() as conn:
            rows = conn.execute(
                "SELECT a.id FROM analyses a "
                "JOIN job_meta m ON m.analysis_id = a.id "
                "WHERE a.status IN ('queued', 'running') "
                "ORDER BY a.started_at, a.id").fetchall()
        ids = [r["id"] for r in rows]
        for aid in ids:
            self._queue.put(aid)
        return ids

    def _get_retriever(self):
        with self._retriever_lock:
            if self._retriever is None:
                _collection, self._retriever = self._retriever_loader()
            return self._retriever

    # ------------------------------------------------------------ submitting
    def submit(self, filename, data, scope=None, model=None, top_k=5):
        name = re.split(r"[\\/]", filename or "")[-1]
        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED_EXT:
            raise ServiceError("Unsupported file type. Use a PDF, DOCX or TXT file.")
        if not data:
            raise ServiceError("The file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ServiceError(
                f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.", 413)
        scope = scope or "all"
        try:
            get_exclusions(scope)
        except ValueError as e:
            raise ServiceError(str(e))
        model = (model or rd.DEFAULT_MODEL).strip()
        if not MODEL_RE.match(model):
            raise ServiceError("Invalid model name.")
        if not 1 <= int(top_k) <= 10:
            raise ServiceError("top_k must be between 1 and 10.")

        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "document"
        path = os.path.join(self.upload_dir, f"{int(time.time() * 1000)}_{safe}")
        with open(path, "wb") as f:
            f.write(data)

        doc_id = rd.document_id_for(path)
        model_key = model if scope == "all" else f"{model}@{scope}"
        with self._db() as conn:
            aid = f"job_{int(time.time())}"
            n = 2
            while conn.execute("SELECT 1 FROM analyses WHERE id = ?",
                               (aid,)).fetchone():
                aid = f"job_{int(time.time())}_{n}"
                n += 1
            with conn:
                conn.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?)",
                             (doc_id, name[:200], rd.now(), 0))
                conn.execute("INSERT INTO analyses VALUES (?,?,?,?,?,?,?)",
                             (aid, doc_id, model_key, "queued", -1, rd.now(), None))
                conn.execute("INSERT INTO job_meta VALUES (?,?,?,?,?,NULL)",
                             (aid, path, scope, model, int(top_k)))
        self._queue.put(aid)
        return aid

    # ------------------------------------------------------------ the worker
    def _worker(self):
        while not self._stop.is_set():
            try:
                aid = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if aid is None:
                break
            try:
                self._run_job(aid)
            except Exception:
                # _run_job records its own failures; the worker must not die.
                pass

    def _fail(self, conn, aid, message):
        with conn:
            conn.execute("UPDATE analyses SET status='failed', completed_at=? "
                         "WHERE id=?", (rd.now(), aid))
            conn.execute("UPDATE job_meta SET error=? WHERE analysis_id=?",
                         (message[:500], aid))

    def _run_job(self, aid):
        with self._db() as conn:
            meta = conn.execute(
                "SELECT path, scope, model, top_k FROM job_meta "
                "WHERE analysis_id=?", (aid,)).fetchone()
            row = conn.execute(
                "SELECT document_id, last_completed_clause, status "
                "FROM analyses WHERE id=?", (aid,)).fetchone()
            if not meta or not row or row["status"] in ("done", "failed"):
                return

            try:
                with conn:
                    conn.execute("UPDATE analyses SET status='running' "
                                 "WHERE id=?", (aid,))

                if not self._ollama_check():
                    raise RuntimeError(
                        "Ollama is not running. Start Ollama, then upload the "
                        "document again.")

                try:
                    parsed = parse_document(meta["path"])
                except Exception as e:
                    raise RuntimeError(f"Could not read the document: {e}")
                if not parsed.clauses:
                    why = " ".join(parsed.warnings or []) or (
                        "It may be a scan, a form, or text without stated "
                        "obligations.")
                    raise RuntimeError("No judgeable clauses were found. " + why)

                doc_id = row["document_id"]
                with conn:
                    conn.execute("UPDATE documents SET clause_count=? WHERE id=?",
                                 (len(parsed.clauses), doc_id))
                    for c in parsed.clauses:
                        conn.execute(
                            "INSERT OR REPLACE INTO clauses VALUES (?,?,?,?,?)",
                            (doc_id, c.index, c.text, c.page, c.marker))

                retriever = self._get_retriever()
                exclusions = get_exclusions(meta["scope"] or "all")

                for c in parsed.clauses[row["last_completed_clause"] + 1:]:
                    if self._stop.is_set():
                        return  # stays 'running'; resumed at the next start
                    for attempt in (1, 2):          # one retry, in case it was a blip
                        with self._use_lock:
                            finding, _docs, _metas = self._analyze(
                                c.text, retriever, meta["model"], meta["top_k"],
                                exclude_titles=exclusions or None)
                        if not model_unreachable(finding):
                            break
                        if attempt == 1:
                            time.sleep(3)
                    else:
                        # An empty verdict must not be saved as if it were a result.
                        raise RuntimeError(
                            f"Ollama stopped answering at clause {c.index}. Start Ollama "
                            f"(see 'ollama list'), then upload the document again.")
                    rd.save_finding(conn, aid, c.index, finding)

                with conn:
                    conn.execute("UPDATE analyses SET status='done', "
                                 "completed_at=? WHERE id=?", (rd.now(), aid))
            except Exception as e:
                self._fail(conn, aid, str(e) or e.__class__.__name__)

    # ------------------------------------------------------------ reading
    def list_jobs(self):
        with self._db() as conn:
            ids = [r["id"] for r in conn.execute(
                "SELECT id FROM analyses WHERE id IN "
                "(SELECT analysis_id FROM job_meta) "
                "ORDER BY started_at DESC, id DESC LIMIT 50")]
        return [self.get_job(i) for i in ids]

    def get_job(self, aid):
        with self._db() as conn:
            r = conn.execute(
                "SELECT a.id, a.status, a.started_at, a.completed_at, "
                "d.filename, d.clause_count, m.scope, m.model, m.error "
                "FROM analyses a JOIN documents d ON d.id = a.document_id "
                "LEFT JOIN job_meta m ON m.analysis_id = a.id WHERE a.id=?",
                (aid,)).fetchone()
            if not r:
                raise ServiceError("No such check.", 404)
            counts = {s: n for s, n in conn.execute(
                "SELECT status, COUNT(*) FROM findings WHERE analysis_id=? "
                "GROUP BY status", (aid,))}
        done = sum(counts.values())
        total = r["clause_count"] or 0
        return {
            "id": r["id"], "filename": r["filename"], "status": r["status"],
            "model": r["model"], "scope": r["scope"] or "all",
            "started_at": r["started_at"], "completed_at": r["completed_at"],
            "total": total, "done": done, "counts": counts,
            "percent": round(100 * done / total) if total else 0,
            "error": r["error"],
        }

    def get_findings(self, aid, order="attention"):
        self.get_job(aid)  # 404 if missing
        with self._db() as conn:
            rows = conn.execute(
                "SELECT f.clause_index, f.clause_text, f.status, f.severity, "
                "f.explanation, f.suggested_fix, f.cited_title, "
                "f.cited_circular_no, f.cited_source_url, f.cited_text, "
                "f.warnings, fb.label AS fb_label "
                "FROM findings f LEFT JOIN feedback fb "
                "ON fb.analysis_id = f.analysis_id "
                "AND fb.clause_index = f.clause_index "
                "WHERE f.analysis_id=? ORDER BY f.clause_index", (aid,)).fetchall()
        out = []
        for r in rows:
            try:
                warnings = json.loads(r["warnings"] or "[]")
            except ValueError:
                warnings = []
            out.append({
                "clause_index": r["clause_index"],
                "clause_text": r["clause_text"],
                "status": r["status"],
                "label": PLAIN_LABEL.get(r["status"], r["status"]),
                "severity": r["severity"],
                "explanation": r["explanation"] or "",
                "suggested_fix": r["suggested_fix"],
                "cited_title": r["cited_title"],
                "cited_circular_no": r["cited_circular_no"],
                "cited_source_url": r["cited_source_url"],
                "cited_text": r["cited_text"],
                "warnings": warnings,
                # No retrieved text supports it: the model's opinion only.
                "unverified": (r["status"] != "NOT_APPLICABLE"
                               and not r["cited_text"]),
                "attention": r["status"] in ATTENTION,
                "feedback": ({"label": r["fb_label"]} if r["fb_label"] else None),
            })
        if order == "attention":
            # Flagged first, and a possible violation before a clause that
            # merely needs review, then in document order.
            out.sort(key=lambda f: (not f["attention"], f["status"] != "NON_COMPLIANT",
                                    f["clause_index"]))
        return out

    # ------------------------------------------------------------ searching
    def search(self, query, scope=None, top_k=5, current_only=True):
        """Standalone regulation search: the passages that best match a plain
        question, independent of any uploaded document."""
        q = " ".join((query or "").split())
        if len(q) < 2:
            raise ServiceError("Type at least two characters.")
        if len(q) > 300:
            raise ServiceError("Keep the search under 300 characters.")
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            raise ServiceError("top_k must be a number.")
        if not 1 <= top_k <= 10:
            raise ServiceError("top_k must be between 1 and 10.")
        try:
            exclusions = get_exclusions(scope or "all")
        except ValueError as e:
            raise ServiceError(str(e))
        try:
            retriever = self._get_retriever()
        except Exception as e:
            raise ServiceError("The search models could not be loaded: "
                               + " ".join(str(e).split())[:200], 503)
        scope_kw = {"exclude_titles": exclusions} if exclusions else {}
        if current_only:
            from sebi_versions import superseded_ids
            older = superseded_ids()
            if older:
                scope_kw["exclude_docs"] = older
            scope_kw["demote_historical"] = True
        with self._use_lock:
            docs, metas, _ids, _sim = retriever.search(
                q, top_k=top_k, candidates=30, **scope_kw)
        return [{"rank": i + 1,
                 "title": (m or {}).get("title") or "",
                 "category": (m or {}).get("category") or "",
                 "date": (m or {}).get("date") or "",
                 "circular_no": (m or {}).get("circular_no") or "",
                 "source_url": (m or {}).get("source_url") or "",
                 "text": d or ""}
                for i, (d, m) in enumerate(zip(docs, metas))]

    # ------------------------------------------------------------ changing
    def set_feedback(self, aid, clause_index, label):
        if label not in FEEDBACK_LABELS and label != "clear":
            raise ServiceError("Unknown feedback label.")
        with self._db() as conn:
            if not conn.execute(
                    "SELECT 1 FROM findings WHERE analysis_id=? AND "
                    "clause_index=?", (aid, clause_index)).fetchone():
                raise ServiceError("No such finding.", 404)
            with conn:
                if label == "clear":
                    conn.execute("DELETE FROM feedback WHERE analysis_id=? AND "
                                 "clause_index=?", (aid, clause_index))
                else:
                    conn.execute("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?)",
                                 (aid, clause_index, label, rd.now()))

    def delete_job(self, aid):
        job = self.get_job(aid)
        if job["status"] in ("queued", "running"):
            raise ServiceError("This check is still running.", 409)
        with self._db() as conn:
            meta = conn.execute("SELECT path FROM job_meta WHERE analysis_id=?",
                                (aid,)).fetchone()
            doc_id = conn.execute("SELECT document_id FROM analyses WHERE id=?",
                                  (aid,)).fetchone()["document_id"]
            with conn:
                for table, col in (("findings", "analysis_id"),
                                   ("feedback", "analysis_id"),
                                   ("job_meta", "analysis_id")):
                    conn.execute(f"DELETE FROM {table} WHERE {col}=?", (aid,))
                conn.execute("DELETE FROM analyses WHERE id=?", (aid,))
                still_used = conn.execute(
                    "SELECT 1 FROM analyses WHERE document_id=?",
                    (doc_id,)).fetchone()
                if not still_used:
                    conn.execute("DELETE FROM clauses WHERE document_id=?", (doc_id,))
                    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            path_in_use = meta and conn.execute(
                "SELECT 1 FROM job_meta WHERE path=?", (meta["path"],)).fetchone()
        if meta and not path_in_use:
            with contextlib.suppress(OSError):
                os.remove(meta["path"])

    # ------------------------------------------------------------ reports
    def report_csv(self, aid):
        job = self.get_job(aid)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["clause", "result", "severity", "unverified", "notes", "clause_text",
                    "explanation", "suggested_fix", "cited_regulation",
                    "cited_source", "reviewer_verdict"])
        for f in self.get_findings(aid, order="index"):
            fb = (f["feedback"] or {}).get("label")
            w.writerow([_csv_safe(v) for v in [
                f["clause_index"] + 1, f["label"], f["severity"],
                "yes" if f["unverified"] else "no",
                " | ".join(f["warnings"] or []), f["clause_text"],
                f["explanation"], f["suggested_fix"] or "",
                f["cited_title"] or "", f["cited_source_url"] or "",
                FEEDBACK_TEXT.get(fb, "")]])
        return job["filename"], out.getvalue()

    def report_html(self, aid):
        job = self.get_job(aid)
        findings = self.get_findings(aid, order="attention")
        e = html.escape

        def block(f):
            fb = (f["feedback"] or {}).get("label")
            parts = [f'<section class="f"><h3>Clause {f["clause_index"] + 1}: '
                     f'{e(f["label"])}']
            if f["severity"] not in (None, "", "NONE"):
                parts.append(f' <span class="sev">severity {e(f["severity"])}</span>')
            if f["unverified"]:
                parts.append(' <span class="tag">UNVERIFIED</span>')
            parts.append("</h3>")
            parts.append(f'<p class="clause">{e(f["clause_text"])}</p>')
            for w in f["warnings"]:
                if w.startswith("Figure check:"):
                    parts.append(f'<p class="warn"><b>The figures may not match.</b> '
                                 f'{e(w[len("Figure check:"):].strip())}</p>')
            for w in f["warnings"]:
                for tag, title in (("No rule found:", "No rule found."), ("Weak match:", "Weak match.")):
                    if w.startswith(tag):
                        parts.append(f'<p class="warn"><b>{title}</b> {e(w[len(tag):].strip())}</p>')
            if f["explanation"]:
                parts.append(f'<p><b>Model\'s explanation:</b> {e(f["explanation"])}</p>')
            if f["suggested_fix"]:
                parts.append(f'<p><b>Suggested fix:</b> {e(f["suggested_fix"])}</p>')
            if f["cited_text"]:
                parts.append(f'<div class="cite"><b>Cited regulation:</b> '
                             f'{e(f["cited_title"] or "")}'
                             f'<blockquote>{e(f["cited_text"])}</blockquote></div>')
            elif f["status"] != "NOT_APPLICABLE":
                parts.append('<p class="warn">No retrieved regulation text supports '
                             'this. The explanation is the model\'s opinion, not a '
                             'statement of what SEBI requires. Check before relying '
                             'on it.</p>')
            if fb:
                parts.append(f'<p class="rev">Reviewer: {e(FEEDBACK_TEXT[fb])}</p>')
            parts.append("</section>")
            return "".join(parts)

        attention = [f for f in findings if f["attention"]]
        rest = [f for f in findings if not f["attention"]]
        counts = "".join(f"<li>{e(PLAIN_LABEL.get(s, s))}: {n}</li>"
                         for s, n in sorted(job["counts"].items()))
        rest_rows = "".join(
            f'<tr><td>{f["clause_index"] + 1}</td><td>{e(f["label"])}</td>'
            f'<td>{"unverified" if f["unverified"] else ""}</td>'
            f'<td>{e(" ".join(f["clause_text"].split())[:140])}</td></tr>'
            for f in rest)
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>RegSentinel report: {e(job["filename"])}</title>
<style>
body{{font:15px/1.5 system-ui,Segoe UI,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1d2330}}
h1{{font-size:1.5rem}} h2{{margin-top:2rem;font-size:1.15rem}} h3{{font-size:1rem;margin:0 0 .4rem}}
.f{{border:1px solid #d5d9e2;border-radius:8px;padding:.8rem 1rem;margin:.8rem 0;break-inside:avoid}}
.clause{{background:#f4f6fa;padding:.5rem .7rem;border-radius:6px;white-space:pre-wrap}}
.tag{{border:1px dashed #a05a00;color:#a05a00;border-radius:4px;padding:0 .35rem;font-size:.75rem}}
.sev{{color:#6b7280;font-weight:400;font-size:.85rem}}
.warn{{color:#8a4b00}} .rev{{font-weight:600}}
blockquote{{margin:.4rem 0 0;padding-left:.8rem;border-left:3px solid #c3c9d6;white-space:pre-wrap;color:#374151}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}} td{{border-top:1px solid #e3e6ee;padding:.3rem .4rem;vertical-align:top}}
.note{{font-size:.85rem;color:#4b5563;border-top:1px solid #d5d9e2;margin-top:2rem;padding-top:.8rem}}
</style></head><body>
<h1>RegSentinel report</h1>
<p><b>Document:</b> {e(job["filename"])}<br>
<b>Checked:</b> {e(job["started_at"] or "")}<br>
<b>Model:</b> {e(job["model"] or "")} &nbsp; <b>Filing type:</b> {e(job["scope"])}<br>
<b>Clauses checked:</b> {job["done"]} of {job["total"]}</p>
<ul>{counts}</ul>
<h2>Needs attention ({len(attention)})</h2>
{"".join(block(f) for f in attention) or "<p>Nothing was flagged.</p>"}
<h2>No issue found, or not applicable ({len(rest)})</h2>
<table>{rest_rows}</table>
<p class="note">This report flags candidates for human review. It does not give
legal advice and does not certify that a document complies. "No issue found"
means the clause looked consistent with the passage the model was shown, not
that it was checked against every rule. A finding marked UNVERIFIED has no
supporting regulation text.</p>
</body></html>"""

    # ------------------------------------------------------------ health
    def health(self):
        now = time.time()
        if self._health_cache[1] and now - self._health_cache[0] < 20:
            return self._health_cache[1]
        info = {"ollama": bool(self._ollama_check()), "index_chunks": None}
        try:
            import chromadb
            from sebi_config import CHROMA_DIR, COLLECTION_NAME
            info["index_chunks"] = chromadb.PersistentClient(
                path=CHROMA_DIR).get_collection(COLLECTION_NAME).count()
        except Exception:
            pass
        self._health_cache = (now, info)
        return info
