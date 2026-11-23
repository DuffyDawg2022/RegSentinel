"""
sebi_api.py
===========
The upload page and its API. Start it with:

    python sebi_api.py

then open http://localhost:8000 (it opens itself after a moment).

WHAT IT DOES
  Upload a filing, choose the filing type, and watch the clauses being
  checked. Each finding shows the model's explanation and the regulation text
  it relied on, or says plainly that no text supports it. Mark each finding
  confirmed, false positive or needs review, and download the report.

PRIVACY
  Listens on this computer only (127.0.0.1). The page loads nothing from the
  internet: no outside scripts, fonts or images. Requests are accepted only
  for the host names localhost and 127.0.0.1, which stops a web page on
  another site from reaching it through DNS rebinding, and changes need a
  custom header that a page on another site cannot send.

PROGRESS
  The page asks for progress every two seconds. The design document called
  for WebSocket streaming; polling does the same job here with less to go
  wrong, and it is simpler to resume after a restart.
"""
import threading
import webbrowser
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from sebi_service import MAX_UPLOAD_BYTES, AnalysisService, ServiceError

HOST, PORT = "127.0.0.1", 8000

PAGE_CSP = ("default-src 'none'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; "
            "form-action 'self'; base-uri 'none'")
REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'"


class FeedbackBody(BaseModel):
    label: str


def create_app(service=None, allowed_hosts=None):
    svc = service or AnalysisService()

    @asynccontextmanager
    async def lifespan(_app):
        svc.start()
        svc.resume_unfinished()
        yield
        svc.stop()

    app = FastAPI(title="RegSentinel", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=allowed_hosts or ["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def safe_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    def require_ui_header(x_regsentinel: str | None = Header(default=None)):
        # A page on another site can submit a form here, but it cannot add
        # this header without a cross-origin permission this app never gives.
        if x_regsentinel != "1":
            raise HTTPException(403, "Missing X-RegSentinel header.")

    def call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ServiceError as e:
            raise HTTPException(e.status, str(e))

    def clean_id(aid: str):
        if not (aid.startswith("job_") and aid.replace("_", "").isalnum()):
            raise HTTPException(404, "No such check.")
        return aid

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(INDEX_HTML, headers={"Content-Security-Policy": PAGE_CSP})

    @app.get("/api/health")
    def health():
        return svc.health()

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1, max_length=400),
               scope: str = "all", top_k: int = 5):
        return call(svc.search, q, scope, top_k)

    @app.get("/api/jobs")
    def list_jobs():
        return svc.list_jobs()

    @app.post("/api/jobs", dependencies=[Depends(require_ui_header)])
    def create_job(file: UploadFile = File(...), scope: str = Form("all"),
                   model: str = Form(""), top_k: int = Form(5)):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        aid = call(svc.submit, file.filename, data, scope, model or None, top_k)
        return {"id": aid}

    @app.get("/api/jobs/{aid}")
    def get_job(aid: str):
        return call(svc.get_job, clean_id(aid))

    @app.get("/api/jobs/{aid}/findings")
    def get_findings(aid: str, order: str = "attention"):
        return call(svc.get_findings, clean_id(aid),
                    "index" if order == "index" else "attention")

    @app.post("/api/jobs/{aid}/findings/{clause_index}/feedback",
              dependencies=[Depends(require_ui_header)])
    def set_feedback(aid: str, clause_index: int, body: FeedbackBody):
        call(svc.set_feedback, clean_id(aid), clause_index, body.label)
        return {"ok": True}

    @app.delete("/api/jobs/{aid}", dependencies=[Depends(require_ui_header)])
    def delete_job(aid: str):
        call(svc.delete_job, clean_id(aid))
        return {"ok": True}

    @app.get("/api/jobs/{aid}/report.html")
    def report_html(aid: str):
        page = call(svc.report_html, clean_id(aid))
        return HTMLResponse(page, headers={"Content-Security-Policy": REPORT_CSP})

    @app.get("/api/jobs/{aid}/report.csv")
    def report_csv(aid: str):
        _name, text = call(svc.report_csv, clean_id(aid))
        return Response(
            "\ufeff" + text, media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition":
                     f'attachment; filename="regsentinel-{aid}.csv"'})

    return app


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>RegSentinel</title>
<style>
:root{
  --paper:#f5f6f8; --surface:#ffffff; --ink:#17212b; --muted:#5a6675; --rule:#d8dee6; --tint:#eef2f6;
  --accent:#0f5f6b; --accent-ink:#ffffff; --accent-soft:#e1eff1;
  --violation:#9b2c2c; --review:#8f5a00; --ok:#2f6b4a; --na:#66717f;
  --notice:#fbf3e2;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Charter,"Book Antiqua",Georgia,serif;
  --sans:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,"Helvetica Neue",sans-serif;
}
@media (prefers-color-scheme: dark){
  :root{
    --paper:#11161c; --surface:#19202a; --ink:#e6ebf0; --muted:#98a5b3; --rule:#2b3643; --tint:#202934;
    --accent:#5cc2cf; --accent-ink:#08191c; --accent-soft:#17323a;
    --violation:#f09090; --review:#e6b560; --ok:#7fc9a0; --na:#9aa6b3;
    --notice:#2a2418;
  }
}
*{box-sizing:border-box}
[hidden]{display:none !important}
html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font:15.5px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
button,input,select{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.skip{position:absolute;left:-999px;top:0;background:var(--accent);color:var(--accent-ink);padding:.5rem 1rem;z-index:10}
.skip:focus{left:0}
a{color:var(--accent)}
h1,h2,h3{font-family:var(--serif);font-weight:600;line-height:1.25;margin:0}
h1{font-size:1.75rem;letter-spacing:-.01em}
h2{font-size:1.2rem}
p{margin:0}
.meta{color:var(--muted);font-size:.9rem}
.empty{color:var(--muted);padding:2.5rem 1rem;text-align:center}

/* top bar */
.top{display:flex;align-items:center;gap:2rem;max-width:1280px;margin:0 auto;padding:.9rem 1.25rem 0;flex-wrap:wrap}
.brand{font:700 1.35rem var(--serif);letter-spacing:-.01em}
.tabs{display:flex;gap:1.5rem;flex:1}
.tabs button{background:none;border:0;border-bottom:2px solid transparent;padding:.45rem 0;cursor:pointer;color:var(--muted)}
.tabs button[aria-selected="true"]{color:var(--ink);border-bottom-color:var(--accent);font-weight:600}
.health{font-size:.88rem;color:var(--muted);display:flex;align-items:center;gap:.45rem}
.health::before{content:"";width:.55rem;height:.55rem;border-radius:50%;background:var(--muted)}
.health.ok::before{background:var(--ok)}
.health.bad{color:var(--violation);font-weight:600}
.health.bad::before{background:var(--violation)}
.rule{border:0;border-top:1px solid var(--rule);margin:.35rem 0 0}
main{max-width:1280px;margin:0 auto;padding:1.5rem 1.25rem 2rem}

/* controls */
button.primary{background:var(--accent);color:var(--accent-ink);border:1px solid var(--accent);border-radius:3px;padding:.55rem 1.1rem;font-weight:600;cursor:pointer}
button.primary:disabled{opacity:.55;cursor:default}
button.quiet{background:none;border:1px solid var(--rule);border-radius:3px;padding:.4rem .8rem;cursor:pointer}
button.quiet:hover{border-color:var(--accent)}
button.link{background:none;border:0;padding:0;color:var(--accent);cursor:pointer;text-decoration:underline}
button.danger{background:none;border:0;padding:0;color:var(--violation);cursor:pointer;text-decoration:underline}
button:disabled{cursor:default}
input[type=file],input[type=search],select{width:100%;padding:.5rem .6rem;border:1px solid var(--rule);border-radius:3px;background:var(--surface)}
label{display:block;font-weight:600;margin:1rem 0 .3rem}
label .hint{display:block;font-weight:400;color:var(--muted);font-size:.86rem}
.msg{margin-left:.7rem;color:var(--muted)}
.error{color:var(--violation);margin:.6rem 0}

/* home */
.home{display:grid;grid-template-columns:minmax(300px,420px) 1fr;gap:3rem;align-items:start}
.lede{margin:.6rem 0 1.2rem;max-width:34rem;color:var(--muted)}
.caution{margin-top:1.4rem;max-width:34rem;font-size:.9rem;color:var(--muted);border-top:1px solid var(--rule);padding-top:.9rem}
.history h2{margin-bottom:.5rem}
.joblist{list-style:none;margin:0;padding:0;border-top:1px solid var(--rule)}
.joblist li{border-bottom:1px solid var(--rule)}
.jobrow{display:grid;grid-template-columns:1fr auto;gap:.1rem 1rem;width:100%;text-align:left;background:none;border:0;padding:.8rem .4rem;cursor:pointer}
.jobrow:hover{background:var(--tint)}
.jobrow .jn{font-family:var(--serif);font-size:1.05rem;overflow-wrap:anywhere}
.jobrow .js{grid-row:1;grid-column:2;color:var(--muted);font-size:.88rem;align-self:center}
.jobrow .jm{grid-column:1 / -1;color:var(--muted);font-size:.88rem;display:flex;flex-wrap:wrap;gap:0 1.1rem}

/* job header */
.jobhead{margin-bottom:1rem}
.jobhead h1{margin:.3rem 0 .15rem;overflow-wrap:anywhere}
.bar{height:6px;background:var(--rule);border-radius:3px;overflow:hidden;margin:.7rem 0 .3rem;max-width:32rem}
#barFill{height:100%;width:0;background:var(--accent);transition:width .4s}
.jobactions{display:flex;flex-wrap:wrap;gap:1.2rem;margin-top:.6rem;font-size:.92rem}

/* filters */
.toolbar{border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);padding:.55rem 0;margin-bottom:1.1rem}
.filters{display:flex;flex-wrap:wrap;gap:.2rem 1.3rem}
.filters button{background:none;border:0;border-bottom:2px solid transparent;padding:.3rem 0;cursor:pointer;color:var(--muted)}
.filters button[aria-pressed="true"]{color:var(--ink);font-weight:600;border-bottom-color:var(--accent)}
.filters .n{font-variant-numeric:tabular-nums;margin-left:.3rem}
.subfilters{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem 1.4rem;margin-top:.55rem;font-size:.92rem}
.subfilters label{display:flex;align-items:center;gap:.4rem;margin:0;font-weight:400}
.subfilters input[type=search]{width:15rem}
#reviewed{margin-left:auto}

/* review area */
.reviewgrid{display:grid;grid-template-columns:minmax(260px,340px) 1fr;gap:1.6rem;align-items:start}
.listwrap{position:sticky;top:.8rem}
.list{list-style:none;margin:0;padding:0;max-height:calc(100vh - 14rem);min-height:8rem;overflow:auto;border:1px solid var(--rule);border-radius:3px;background:var(--surface)}
.list li{border-bottom:1px solid var(--rule)}
.list li:last-child{border-bottom:0}
.row{display:grid;grid-template-columns:1fr auto;gap:.15rem .6rem;width:100%;text-align:left;background:none;border:0;border-left:4px solid var(--na);padding:.6rem .7rem .6rem .6rem;cursor:pointer}
.row:hover{background:var(--tint)}
.row.sel{background:var(--accent-soft)}
.row.s-violation{border-left-color:var(--violation)}
.row.s-review{border-left-color:var(--review)}
.row.s-ok{border-left-color:var(--ok)}
.row .rn{font-weight:600}
.row .rt{display:flex;flex-wrap:wrap;gap:0 .6rem;justify-content:flex-end;font-size:.82rem;color:var(--muted)}
.row .rs{grid-column:1 / -1;font-family:var(--serif);font-size:.95rem;color:var(--muted);overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.row .rt .unv{color:var(--review)}
.keys{margin-top:.6rem;font-size:.84rem;color:var(--muted)}

/* detail */
.detail{background:var(--surface);border:1px solid var(--rule);border-radius:3px;padding:1.4rem 1.6rem 1.2rem;min-height:14rem}
.dhead{display:flex;flex-wrap:wrap;align-items:baseline;gap:.3rem 1rem;margin-bottom:.3rem}
.dhead h2{font-size:1.45rem}
.state{font-weight:600}
.state.violation{color:var(--violation)} .state.review{color:var(--review)} .state.ok{color:var(--ok)} .state.na{color:var(--na)}
.state::before{content:"";display:inline-block;width:.6rem;height:.6rem;border-radius:50%;background:currentColor;margin-right:.4rem}
.tag{font-size:.88rem;color:var(--muted)}
.tag.unv{color:var(--review);font-weight:600}
.verdict{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;margin:.9rem 0 1.3rem}
.verdict .vl{font-weight:600;margin-right:.3rem}
.verdict button{background:var(--surface);border:1px solid var(--rule);border-radius:3px;padding:.35rem .8rem;cursor:pointer}
.verdict button:hover{border-color:var(--accent)}
.verdict button[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:var(--accent-ink);font-weight:600}
.verdict kbd{font:inherit;font-size:.78rem;opacity:.7;margin-left:.4rem}
.panes{display:grid;grid-template-columns:1fr 1fr;gap:1.6rem}
.pane h3{font:600 .95rem var(--sans);color:var(--muted);margin-bottom:.45rem}
.text{font-family:var(--serif);font-size:1.06rem;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere;max-height:24rem;overflow:auto}
.doc .text{padding-right:.4rem}
.reg{border-left:3px solid var(--accent);padding-left:1rem}
.reg .src{font-weight:600;margin-bottom:.4rem;overflow-wrap:anywhere}
.reg .note{margin-top:.6rem;font-size:.84rem;color:var(--muted)}
.notice{border:1px solid var(--review);border-left-width:4px;background:var(--notice);border-radius:3px;padding:.8rem 1rem}
.notice b{display:block;margin-bottom:.25rem}
.notice.figure{margin:0 0 1.3rem}
.notice.figure p+p{margin-top:.3rem}
.notice details{margin-top:.55rem;font-size:.9rem}
.notice summary{cursor:pointer;color:var(--muted)}
.notice ul{margin:.4rem 0 0 1.1rem;padding:0}
.said{margin-top:1.4rem;border-top:1px solid var(--rule);padding-top:1rem}
.said h3{font:600 .95rem var(--sans);color:var(--muted);margin-bottom:.35rem}
.said p+h3{margin-top:.9rem}
.said p{max-width:46rem}
.dnav{display:flex;justify-content:space-between;margin-top:1.3rem;padding-top:.8rem;border-top:1px solid var(--rule)}

/* search */
.searchform{display:grid;grid-template-columns:1fr 15rem auto;gap:.6rem;max-width:52rem;margin:1rem 0 .6rem}
.results{list-style:none;margin:1rem 0 0;padding:0;max-width:52rem;counter-reset:r}
.results li{padding:1.1rem 0;border-top:1px solid var(--rule)}
.results h3{font:600 1.05rem var(--serif);overflow-wrap:anywhere}
.results .m{display:flex;flex-wrap:wrap;gap:.2rem 1.1rem;color:var(--muted);font-size:.86rem;margin:.2rem 0 .5rem}
.results .text{border-left:3px solid var(--accent);padding-left:1rem;max-height:14rem}

footer{max-width:1280px;margin:0 auto;padding:1rem 1.25rem 2rem;border-top:1px solid var(--rule);color:var(--muted);font-size:.86rem}
.toast{position:fixed;left:50%;bottom:1.2rem;transform:translateX(-50%);background:var(--ink);color:var(--paper);padding:.6rem 1rem;border-radius:3px;max-width:90vw;z-index:20}
.toast.bad{background:var(--violation);color:#fff}

@media (max-width:900px){
  .home,.reviewgrid,.panes{grid-template-columns:1fr}
  .listwrap{position:static}
  .list{max-height:16rem}
  .searchform{grid-template-columns:1fr}
  #reviewed{margin-left:0}
  .tabs{order:3;flex-basis:100%;gap:1.4rem}
  .detail{padding:1.1rem}
}
@media (prefers-reduced-motion: reduce){
  html{scroll-behavior:auto}
  #barFill{transition:none}
}
</style>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <div class="brand">RegSentinel</div>
  <nav class="tabs" aria-label="Sections">
    <button type="button" id="tabCheck" data-tab="check" aria-selected="true">Check a document</button>
    <button type="button" id="tabSearch" data-tab="search" aria-selected="false">Search regulations</button>
  </nav>
  <div id="health" class="health" role="status">Checking</div>
</header>
<div class="top"><hr class="rule" style="flex:1"></div>

<main id="main">
  <section id="paneCheck">
    <div id="home" class="home">
      <section class="start">
        <h1>Check a filing against SEBI regulations</h1>
        <p class="lede">Upload a policy or filing. Each clause is compared with the SEBI text that applies to it, and anything that looks wrong is flagged for you to review. It runs on this computer and sends nothing over the internet.</p>
        <form id="uploadForm">
          <label for="file">Document<span class="hint">PDF, DOCX or TXT, up to 25 MB</span></label>
          <input type="file" id="file" accept=".pdf,.docx,.txt" required>
          <label for="scope">Filing type<span class="hint">Skips regulations written for other kinds of entity</span></label>
          <select id="scope">
            <option value="listed_company">Listed company</option>
            <option value="all">Any (search all SEBI regulations)</option>
          </select>
          <p style="margin-top:1.2rem"><button type="submit" id="runBtn" class="primary">Run check</button><span id="uploadMsg" class="msg" role="status"></span></p>
        </form>
        <p class="caution">This tool flags candidates for review. It does not give legal advice or certify that a document complies.</p>
      </section>
      <section class="history">
        <h2>Previous checks</h2>
        <ul id="jobs" class="joblist"></ul>
      </section>
    </div>

    <div id="jobView" hidden>
      <div class="jobhead">
        <button type="button" id="backBtn" class="link">All checks</button>
        <h1 id="jobTitle"></h1>
        <p id="jobMeta" class="meta"></p>
        <div id="progressWrap">
          <div class="bar"><div id="barFill"></div></div>
          <p id="progressText" class="meta"></p>
        </div>
        <p id="jobError" class="error" hidden></p>
        <div class="jobactions">
          <a id="openReport" target="_blank" rel="noopener">Open report</a>
          <a id="dlCsv">Download CSV</a>
          <button type="button" id="delBtn" class="danger">Delete this check</button>
        </div>
      </div>
      <div class="toolbar">
        <div id="filters" class="filters" role="group" aria-label="Show"></div>
        <div class="subfilters">
          <label><input type="checkbox" id="fUnver"> Unverified only</label>
          <label><input type="checkbox" id="fUnrev"> Not yet reviewed</label>
          <input type="search" id="fText" placeholder="Search these clauses" aria-label="Search these clauses">
          <span id="reviewed" class="meta"></span>
        </div>
      </div>
      <div class="reviewgrid">
        <div class="listwrap">
          <ul id="list" class="list"></ul>
          <p class="keys">J and K move between clauses. 1, 2 and 3 record a verdict.</p>
        </div>
        <article id="detail" class="detail" aria-live="polite"></article>
      </div>
    </div>
  </section>

  <section id="paneSearch" hidden>
    <h1>Search the regulations</h1>
    <p class="lede">Ask in plain words. The results are the SEBI passages that match best, with a link to the source. No document is needed.</p>
    <form id="searchForm" class="searchform">
      <input type="search" id="q" placeholder="For example: when must the trading window close" aria-label="Search the regulations" required minlength="2" maxlength="300">
      <select id="sscope" aria-label="Filing type">
        <option value="all">Any (all SEBI regulations)</option>
        <option value="listed_company">Listed company</option>
      </select>
      <button type="submit" id="sBtn" class="primary">Search</button>
    </form>
    <p id="sMsg" class="meta" role="status"></p>
    <ol id="sResults" class="results"></ol>
  </section>
</main>

<footer>
  &ldquo;No issue found&rdquo; means a clause looked consistent with the passage the model was shown, not that it was checked against every rule.
  A finding marked Unverified has no supporting regulation text: treat it as the model&rsquo;s opinion.
</footer>
<div id="toast" class="toast" role="status" aria-live="polite" hidden></div>

<script>
"use strict";
const HDR = {"X-RegSentinel": "1"};
const STATUS = {
  NON_COMPLIANT: {label: "Possible violation", cls: "violation"},
  NEEDS_REVIEW: {label: "Needs review", cls: "review"},
  COMPLIANT: {label: "No issue found", cls: "ok"},
  NOT_APPLICABLE: {label: "Not applicable", cls: "na"},
};
const STATUS_ORDER = ["NON_COMPLIANT", "NEEDS_REVIEW", "COMPLIANT", "NOT_APPLICABLE"];
const VERDICTS = [["confirmed", "Confirmed issue", "1"], ["false_positive", "False positive", "2"],
                  ["needs_review", "Needs review", "3"]];
const VERDICT_TEXT = Object.fromEntries(VERDICTS.map((v) => [v[0], v[1]]));
const $ = (id) => document.getElementById(id);

// Builds DOM nodes. Strings are always appended as text, never as HTML, so
// text taken from an uploaded document cannot inject markup.
function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid);
  }
  return node;
}

const state = {tab: "check", id: null, job: null, findings: [], sel: null, filter: "attention",
               unver: false, unrev: false, q: "", timer: null, key: ""};

let toastTimer = null;
function toast(message, bad) {
  const t = $("toast");
  t.textContent = message;
  t.className = "toast" + (bad ? " bad" : "");
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, bad ? 6000 : 3000);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.status + " " + r.statusText;
    try {
      const j = await r.json();
      if (j && j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch (e) { /* keep the status text */ }
    throw new Error(msg);
  }
  return r;
}
const getJson = async (path) => (await api(path)).json();
const enc = encodeURIComponent;
const when = (iso) => (iso || "").replace("T", " ").slice(0, 16);

/* ---------------------------------------------------------------- tabs */
function showTab(name) {
  state.tab = name;
  $("paneCheck").hidden = name !== "check";
  $("paneSearch").hidden = name !== "search";
  for (const b of document.querySelectorAll(".tabs button")) {
    b.setAttribute("aria-selected", b.dataset.tab === name ? "true" : "false");
  }
  if (name === "search") $("q").focus();
}
for (const b of document.querySelectorAll(".tabs button")) b.addEventListener("click", () => showTab(b.dataset.tab));

/* ---------------------------------------------------------------- health */
async function loadHealth() {
  const box = $("health");
  try {
    const h = await getJson("/api/health");
    if (!h.ollama) {
      box.className = "health bad";
      box.textContent = "Ollama is not running. Start it, then reload this page.";
    } else {
      box.className = "health ok";
      box.textContent = "Ready" + (h.index_chunks ? ", " + h.index_chunks.toLocaleString() + " regulation passages indexed" : "");
    }
  } catch (e) {
    box.className = "health bad";
    box.textContent = "Cannot reach the app: " + e.message;
  }
}

/* ---------------------------------------------------------------- home */
const statusWord = (job) => ({queued: "Waiting", running: "Running", done: "Finished", failed: "Stopped"}[job.status] || job.status);

async function loadJobs() {
  const box = $("jobs");
  let jobs = [];
  try { jobs = await getJson("/api/jobs"); }
  catch (e) { box.replaceChildren(el("li", {class: "error"}, e.message)); return; }
  if (!jobs.length) { box.replaceChildren(el("li", {class: "empty"}, "No checks yet. Upload a document to start one.")); return; }
  box.replaceChildren(...jobs.map((j) => {
    const flagged = (j.counts.NON_COMPLIANT || 0) + (j.counts.NEEDS_REVIEW || 0);
    const detail = j.status === "done" ? flagged + " flagged of " + j.total + " clauses"
                                       : j.done + " of " + (j.total || "?") + " clauses";
    return el("li", {}, el("button", {type: "button", class: "jobrow", onclick: () => openJob(j.id)},
      el("span", {class: "jn"}, j.filename), el("span", {class: "js"}, statusWord(j)),
      el("span", {class: "jm"}, el("span", {}, when(j.started_at)), el("span", {}, detail))));
  }));
}

function showHome() {
  clearInterval(state.timer); state.timer = null;
  state.id = null; state.job = null; state.findings = []; state.sel = null;
  $("jobView").hidden = true;
  $("home").hidden = false;
  loadJobs();
}

$("backBtn").addEventListener("click", showHome);

$("uploadForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  form.append("scope", $("scope").value);
  $("runBtn").disabled = true;
  $("uploadMsg").textContent = "Uploading";
  try {
    const r = await api("/api/jobs", {method: "POST", headers: HDR, body: form});
    const j = await r.json();
    $("uploadMsg").textContent = "";
    openJob(j.id);
  } catch (e) {
    $("uploadMsg").textContent = "";
    toast(e.message, true);
  } finally {
    $("runBtn").disabled = false;
  }
});

/* ---------------------------------------------------------------- a check */
function openJob(id) {
  showTab("check");
  clearInterval(state.timer);
  Object.assign(state, {id, job: null, findings: [], sel: null, filter: "attention", unver: false, unrev: false, q: "", key: ""});
  $("fUnver").checked = false; $("fUnrev").checked = false; $("fText").value = "";
  $("home").hidden = true;
  $("jobView").hidden = false;
  $("list").replaceChildren();
  renderDetail();
  state.timer = setInterval(refresh, 2000);
  refresh();
  window.scrollTo(0, 0);
}

function renderJobHead(job) {
  $("jobTitle").textContent = job.filename;
  $("jobMeta").textContent = "Model " + job.model + ".  Filing type: " + job.scope.replace("_", " ") + ".  Started " + when(job.started_at) + ".";
  const live = job.status === "queued" || job.status === "running";
  $("progressWrap").hidden = !live && job.status !== "failed";
  $("barFill").style.width = job.percent + "%";
  const secs = Math.floor((Date.now() - Date.parse(job.started_at)) / 1000);
  const elapsed = Number.isFinite(secs) && secs >= 0 ? " (" + Math.floor(secs / 60) + "m " + (secs % 60) + "s)" : "";
  let text;
  if (job.status === "queued") text = "Waiting to start" + elapsed;
  else if (job.status === "failed") text = "Stopped after " + job.done + " of " + (job.total || "?") + " clauses.";
  else if (job.status === "done") text = "Finished. " + job.done + " clauses checked.";
  else if (!job.total) text = "Reading the document" + elapsed;
  else if (job.done === 0) text = "Loading the models and checking the first clause. This takes a minute or two the first time" + elapsed;
  else text = job.done + " of " + job.total + " clauses checked" + elapsed;
  $("progressText").textContent = text;
  const err = $("jobError");
  err.hidden = !(job.status === "failed" && job.error);
  err.textContent = job.error || "";
  $("openReport").setAttribute("href", "/api/jobs/" + enc(job.id) + "/report.html");
  $("dlCsv").setAttribute("href", "/api/jobs/" + enc(job.id) + "/report.csv");
  $("delBtn").disabled = live;
}

async function refresh() {
  const id = state.id;
  if (!id) return;
  let job;
  try { job = await getJson("/api/jobs/" + enc(id)); }
  catch (e) { if (id === state.id) { clearInterval(state.timer); state.timer = null; $("progressText").textContent = e.message; } return; }
  if (id !== state.id) return;
  state.job = job;
  renderJobHead(job);
  const key = job.done + ":" + job.status;
  if (key !== state.key) {
    state.key = key;
    const list = await getJson("/api/jobs/" + enc(id) + "/findings");
    if (id !== state.id) return;
    state.findings = list;
    if (state.sel === null || !list.some((f) => f.clause_index === state.sel)) {
      const first = visible()[0];
      state.sel = first ? first.clause_index : null;
    }
    renderAll();
  }
  if (job.status === "done" || job.status === "failed") { clearInterval(state.timer); state.timer = null; }
}

/* ---------------------------------------------------------------- filtering */
function visible() {
  const q = state.q.trim().toLowerCase();
  return state.findings.filter((f) => {
    if (state.filter === "attention" && !f.attention) return false;
    if (STATUS[state.filter] && f.status !== state.filter) return false;
    if (state.unver && !f.unverified) return false;
    if (state.unrev && f.feedback) return false;
    if (q && !(f.clause_text + " " + f.explanation).toLowerCase().includes(q)) return false;
    return true;
  });
}

function renderFilters() {
  const all = state.findings;
  const count = (s) => all.filter((f) => f.status === s).length;
  const defs = [["attention", "Needs attention", all.filter((f) => f.attention).length], ["all", "All clauses", all.length]];
  for (const s of STATUS_ORDER) if (count(s)) defs.push([s, STATUS[s].label, count(s)]);
  $("filters").replaceChildren(...defs.map(([key, label, n]) =>
    el("button", {type: "button", "aria-pressed": state.filter === key ? "true" : "false",
                  onclick: () => { state.filter = key; ensureSelection(); renderAll(); }},
       label, el("span", {class: "n"}, n))));
  const flagged = all.filter((f) => f.attention);
  const done = flagged.filter((f) => f.feedback).length;
  $("reviewed").textContent = flagged.length ? "Reviewed " + done + " of " + flagged.length + " flagged" : "";
}

function ensureSelection() {
  const v = visible();
  if (!v.some((f) => f.clause_index === state.sel)) state.sel = v.length ? v[0].clause_index : null;
}

function renderList() {
  const v = visible();
  const box = $("list");
  if (!v.length) {
    box.replaceChildren(el("li", {class: "empty"},
      state.findings.length ? "Nothing matches these filters." : (state.job && state.job.status === "done" ? "No findings." : "Findings appear here as each clause is checked.")));
    return;
  }
  box.replaceChildren(...v.map((f) => {
    const sel = f.clause_index === state.sel;
    const snippet = f.clause_text.replace(/\s+/g, " ").slice(0, 130);
    const tags = [];
    if (f.unverified) tags.push(el("span", {class: "unv"}, "Unverified"));
    if (f.feedback) tags.push(el("span", {}, VERDICT_TEXT[f.feedback.label]));
    return el("li", {}, el("button", {type: "button", class: "row s-" + STATUS[f.status].cls + (sel ? " sel" : ""),
        "aria-current": sel ? "true" : null, onclick: () => select(f.clause_index)},
      el("span", {class: "rn"}, "Clause " + (f.clause_index + 1)),
      el("span", {class: "rt"}, tags),
      el("span", {class: "rs"}, snippet)));
  }));
  const cur = box.querySelector(".row.sel");
  if (cur && cur.scrollIntoView) cur.scrollIntoView({block: "nearest"});
}

/* ---------------------------------------------------------------- detail */
function renderDetail() {
  const box = $("detail");
  const f = state.findings.find((x) => x.clause_index === state.sel);
  if (!f) {
    box.replaceChildren(el("p", {class: "empty"},
      state.findings.length ? "Choose a clause from the list." : "Findings appear here as each clause is checked."));
    return;
  }
  const st = STATUS[f.status];
  const head = el("div", {class: "dhead"}, el("h2", {}, "Clause " + (f.clause_index + 1)),
    el("span", {class: "state " + st.cls}, f.label));
  if (f.severity && f.severity !== "NONE") head.append(el("span", {class: "tag"}, "Severity " + f.severity.toLowerCase()));
  if (f.unverified) head.append(el("span", {class: "tag unv", title: "No retrieved regulation text supports this"}, "Unverified"));

  const verdict = el("div", {class: "verdict", role: "group", "aria-label": "Your verdict"}, el("span", {class: "vl"}, "Your verdict"));
  for (const [key, text, k] of VERDICTS) {
    verdict.append(el("button", {type: "button", "aria-pressed": f.feedback && f.feedback.label === key ? "true" : "false",
                                 onclick: () => setVerdict(f, key)}, text, el("kbd", {}, k)));
  }

  const figs = (f.warnings || []).filter((w) => w.startsWith("Figure check:")).map((w) => w.replace(/^Figure check:\s*/, "")).map((w) => w.charAt(0).toUpperCase() + w.slice(1));
  const figure = figs.length ? el("div", {class: "notice figure"}, el("b", {}, "The figures may not match"),
    ...figs.map((w) => el("p", {}, w)),
    el("p", {class: "meta"}, "Check which figure the regulation text supports.")) : null;

  const lows = (f.warnings || []).filter((w) => w.startsWith("No rule found:") || w.startsWith("Weak match:"));
  const lowmatch = lows.length ? el("div", {class: "notice figure"},
    el("b", {}, lows[0].startsWith("No rule found:") ? "No rule found" : "Weak match"),
    ...lows.map((w) => { const t = w.replace(/^(No rule found|Weak match):\s*/, ""); return el("p", {}, t.charAt(0).toUpperCase() + t.slice(1)); })) : null;

  const docPane = el("section", {class: "pane doc"}, el("h3", {}, "In your document"), el("div", {class: "text"}, f.clause_text));
  let regPane;
  if (f.cited_text) {
    const safe = f.cited_source_url && f.cited_source_url.startsWith("https://");
    regPane = el("section", {class: "pane"}, el("h3", {}, "In SEBI\u2019s text, as retrieved"),
      el("div", {class: "reg"},
        el("div", {class: "src"}, safe ? el("a", {href: f.cited_source_url, target: "_blank", rel: "noopener noreferrer"}, f.cited_title || "source") : (f.cited_title || "")),
        el("div", {class: "text"}, f.cited_text),
        el("p", {class: "note"}, "Shown exactly as retrieved. Check that it governs this clause.")));
  } else if (f.status === "NOT_APPLICABLE") {
    regPane = el("section", {class: "pane"}, el("h3", {}, "In SEBI\u2019s text"),
      el("p", {class: "meta"}, "Nothing in the SEBI text that was retrieved applies to this clause."));
  } else {
    const why = (f.warnings || []).map((w) => el("li", {}, w));
    regPane = el("section", {class: "pane"}, el("h3", {}, "In SEBI\u2019s text"),
      el("div", {class: "notice"}, el("b", {}, "No regulation text supports this finding"),
        el("p", {}, (f.warnings || []).some((w) => w.startsWith("No rule found:"))
          ? "The closest passage the search found was too weak to cite, so none is shown. Treat what the model says as an opinion, and check it against the regulation yourself."
          : "The model gave an opinion but could not point to a passage it was shown. Treat what it says as an opinion, and check it against the regulation yourself."),
        why.length ? el("details", {}, el("summary", {}, "What the system recorded"), el("ul", {}, why)) : null));
  }

  const said = el("div", {class: "said"}, el("h3", {}, "What the model said"), el("p", {}, f.explanation || "No explanation."));
  if (f.suggested_fix) said.append(el("h3", {}, "Suggested fix"), el("p", {}, f.suggested_fix));

  const v = visible();
  const at = v.findIndex((x) => x.clause_index === f.clause_index);
  const nav = el("div", {class: "dnav"},
    el("button", {type: "button", class: "quiet", disabled: at <= 0, onclick: () => move(-1)}, "Previous clause"),
    el("button", {type: "button", class: "quiet", disabled: at < 0 || at >= v.length - 1, onclick: () => move(1)}, "Next clause"));

  box.replaceChildren(...[head, verdict, figure, lowmatch, el("div", {class: "panes"}, docPane, regPane), said, nav].filter(Boolean));
}

function renderAll() { renderFilters(); renderList(); renderDetail(); }

function select(idx) { state.sel = idx; renderList(); renderDetail(); }

function move(delta) {
  const v = visible();
  if (!v.length) return;
  const at = v.findIndex((f) => f.clause_index === state.sel);
  const next = v[Math.max(0, Math.min(v.length - 1, (at < 0 ? 0 : at + delta)))];
  select(next.clause_index);
}

async function setVerdict(f, label) {
  const next = f.feedback && f.feedback.label === label ? "clear" : label;
  try {
    await api("/api/jobs/" + enc(state.id) + "/findings/" + f.clause_index + "/feedback", {
      method: "POST", headers: Object.assign({"Content-Type": "application/json"}, HDR),
      body: JSON.stringify({label: next})});
  } catch (e) { toast(e.message, true); return; }
  const position = visible().findIndex((x) => x.clause_index === f.clause_index);
  f.feedback = next === "clear" ? null : {label: next};
  // A reviewed clause leaves the "not yet reviewed" list. Stay at the same place
  // in the list, which is now the next clause.
  const v = visible();
  if (v.length && !v.some((x) => x.clause_index === f.clause_index)) {
    state.sel = v[Math.min(Math.max(position, 0), v.length - 1)].clause_index;
  }
  renderAll();
}

$("fText").addEventListener("input", () => { state.q = $("fText").value; ensureSelection(); renderAll(); });
$("fUnver").addEventListener("change", () => { state.unver = $("fUnver").checked; ensureSelection(); renderAll(); });
$("fUnrev").addEventListener("change", () => { state.unrev = $("fUnrev").checked; ensureSelection(); renderAll(); });

$("delBtn").addEventListener("click", async () => {
  if (!state.id || !confirm("Delete this check, its findings and the uploaded file from this computer?")) return;
  try { await api("/api/jobs/" + enc(state.id), {method: "DELETE", headers: HDR}); }
  catch (e) { toast(e.message, true); return; }
  toast("Check deleted.");
  showHome();
});

document.addEventListener("keydown", (e) => {
  if (state.tab !== "check" || $("jobView").hidden) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName)) return;
  const f = state.findings.find((x) => x.clause_index === state.sel);
  if (e.key === "j" || e.key === "ArrowDown") { e.preventDefault(); move(1); }
  else if (e.key === "k" || e.key === "ArrowUp") { e.preventDefault(); move(-1); }
  else if (f && ["1", "2", "3"].includes(e.key)) { e.preventDefault(); setVerdict(f, VERDICTS[Number(e.key) - 1][0]); }
});

/* ---------------------------------------------------------------- search */
$("searchForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const q = $("q").value.trim();
  if (q.length < 2) return;
  $("sBtn").disabled = true;
  $("sMsg").textContent = "Searching. The first search loads the models and can take up to a minute.";
  $("sResults").replaceChildren();
  try {
    const res = await getJson("/api/search?q=" + enc(q) + "&scope=" + enc($("sscope").value) + "&top_k=5");
    $("sMsg").textContent = res.length ? res.length + " passages for \u201c" + q + "\u201d, best match first." : "No passages matched \u201c" + q + "\u201d. Try different words.";
    $("sResults").replaceChildren(...res.map((r) => {
      const safe = r.source_url && r.source_url.startsWith("https://");
      const meta = [r.category, r.date, r.circular_no].filter(Boolean).map((m) => el("span", {}, m));
      return el("li", {},
        el("h3", {}, safe ? el("a", {href: r.source_url, target: "_blank", rel: "noopener noreferrer"}, r.title || "source") : (r.title || "source")),
        meta.length ? el("div", {class: "m"}, meta) : null,
        el("div", {class: "text"}, r.text));
    }));
  } catch (e) {
    $("sMsg").textContent = "";
    toast(e.message, true);
  } finally {
    $("sBtn").disabled = false;
  }
});

loadHealth();
loadJobs();
setInterval(loadHealth, 30000);
</script>
</body>
</html>
"""


app = create_app()


def main():
    import uvicorn
    url = f"http://localhost:{PORT}"
    print(f"RegSentinel is starting. Open {url}  (press Ctrl+C to stop)")
    threading.Timer(2.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
