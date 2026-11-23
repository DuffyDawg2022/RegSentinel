"""
sebi_analyze.py
===============
The core of RegSentinel: take one clause from a filing, find the SEBI
regulations that bear on it, and produce a finding that cites the exact
retrieved text.

THE PIPELINE
    clause -> retrieve top-k regulations -> local model judges -> verify -> finding

TWO DESIGN DECISIONS WORTH READING BEFORE CHANGING ANYTHING:

1. THE MODEL MUST BE ABLE TO SAY "NOTHING RELEVANT".
   Retrieval was measured at recall@5 = 65%, so roughly a third of the
   time the governing rule is simply not among the passages the model is
   shown. A model that always produces a finding will, in those cases,
   reach for the least-bad of five irrelevant chunks and dress it up as
   analysis. Design doc §6.1: a plausible-sounding but wrong regulation
   reference is worse than none, because it misleads a reader who might
   not double-check.

   So NOT_APPLICABLE is a first-class answer here, stated repeatedly in
   the prompt and tested for directly (see test_no_answer in
   sebi_analyze_test.py).

2. CITATIONS ARE VERIFIED IN CODE, NOT REQUESTED IN THE PROMPT.
   The model returns the NUMBER of the passage it relied on. That number
   is checked against the passages actually retrieved, and the citation
   text is then taken from the retrieval result — never from the model's
   output. A model cannot fabricate a regulation reference here, because
   it is never the source of one. Design doc §6.1 calls for this to be
   enforced structurally, and this is where that happens.

USAGE:
    python sebi_analyze.py --clause "The company will inform the exchange
                                     of material events within 3 days."
    python sebi_analyze.py --clause-file clause.txt
    python sebi_analyze.py --model qwen2.5:3b     # test the 8GB baseline
"""

import argparse
import json
import os
import re
import sys
import textwrap
import time
from dataclasses import dataclass, field

from sebi_config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, RERANK_MODEL
from sebi_retriever import BM25Index, HybridRetriever

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_NOT_RUNNING = (
    "Ollama is not running, so nothing can be judged. Start it (open the Ollama\n"
    "app, or run  ollama serve  in another Command Prompt window), check it with\n"
    "ollama list, then run this again. Nothing was saved.")


def ollama_base() -> str:
    """Where Ollama listens, e.g. http://127.0.0.1:11434.

    It follows OLLAMA_HOST, which the ollama command itself obeys, so the two
    always agree. And it says 127.0.0.1, not 'localhost': on some Windows
    setups 'localhost' resolves to an IPv6 address first, which Ollama does not
    listen on."""
    host = (os.environ.get("OLLAMA_HOST") or "").strip() or "127.0.0.1:11434"
    host = re.sub(r"^https?://", "", host).rstrip("/")
    name, _, port = host.rpartition(":") if ":" in host else (host, "", "")
    if not port.isdigit():
        name, port = host, "11434"
    if name in ("", "0.0.0.0", "localhost", "::", "[::]"):
        name = "127.0.0.1"
    return f"http://{name}:{port}"


def ollama_session():
    """A connection that ignores proxy settings. A call to this computer must
    never be sent through a proxy, which a Windows update or a VPN can switch on
    without anyone noticing."""
    import requests
    s = requests.Session()
    s.trust_env = False
    return s


def ollama_up(timeout: float = 3.0) -> bool:
    """Is the local model server answering? Checked before a run starts, so a
    stopped Ollama is reported at once, not after twelve clauses were 'judged'
    by a model that was never asked."""
    try:
        return ollama_session().get(ollama_base() + "/api/tags", timeout=timeout).ok
    except Exception:
        return False


def model_unreachable(finding) -> bool:
    return any(w.startswith("could not reach the local model") for w in finding.warnings)

VALID_STATUS = {"COMPLIANT", "NON_COMPLIANT", "NEEDS_REVIEW", "NOT_APPLICABLE"}
VALID_SEVERITY = {"HIGH", "MEDIUM", "LOW", "NONE"}


# The prompt is deliberately blunt about the escape hatch. Earlier drafts
# that mentioned NOT_APPLICABLE once, politely, produced confident
# findings against unrelated passages.
# Asked only when a finding arrives without a passage label. Kept short
# and single-purpose: the model has already decided the status and
# written the explanation, so re-asking the whole question risks changing
# a correct judgement. This asks for the one missing field.
REPAIR_PROMPT = """You analysed this clause and concluded: {status}

Your explanation was: {explanation}

These are the passages you were shown:
{passage_summaries}

Which single passage supports that conclusion? Reply with ONLY the letter \
(for example: C). If none of them genuinely supports it, reply with exactly: \
NONE"""



PROMPT = """You are a SEBI compliance analyst. You are given one clause from a \
company filing, and several passages retrieved from SEBI regulations.

Decide whether any retrieved passage governs the clause, and if so, whether the \
clause complies with it.

HOW TO DECIDE:

1. Does any passage state a rule that governs THIS FILER DOING THIS THING?
   Sharing a topic is not enough. Ask who the passage binds and what activity \
it regulates. A rule about SEBI's own employees does not govern a listed \
company's staff policy. A rule about advisers' branding does not govern an \
office logo.
   - If no passage governs the clause in that sense, answer NOT_APPLICABLE.
   - If one does, you MUST judge the clause against it. Do not answer \
NOT_APPLICABLE merely because the fit is imperfect or the passage is long.

2. If a passage states a specific requirement — a deadline, a threshold, a \
prohibition, a mandatory procedure — compare the clause against it:
   - The clause meets or exceeds the requirement -> COMPLIANT
   - The clause falls short, is slower, is more permissive, or allows what \
the passage forbids -> NON_COMPLIANT

3. VAGUENESS IS NOT COMPLIANCE. If the passage states something specific but \
the clause does not — no figure, no deadline, or words like "adequate", \
"reasonable", "appropriate", "promptly", "generally" standing in for a \
requirement — the clause cannot be verified from its own text. That is \
NEEDS_REVIEW, never COMPLIANT. Repeating the regulation's vocabulary is not \
evidence of meeting it.

4. A prohibition is absolute. If a passage forbids something, a clause that \
permits it with conditions attached is still NON_COMPLIANT.

Both errors are costly. Missing a real violation leaves a compliance gap. \
Inventing one on unrelated text destroys trust in every other finding. Be \
neither lenient nor inventive.

CLAUSE FROM THE FILING:
{clause}

RETRIEVED PASSAGES:
{passages}

Answer with ONLY a JSON object, no other text:
{{
  "status": "COMPLIANT" | "NON_COMPLIANT" | "NEEDS_REVIEW" | "NOT_APPLICABLE",
  "passage_label": "<the LETTER of the passage you relied on, or null>",
  "severity": "HIGH" | "MEDIUM" | "LOW" | "NONE",
  "explanation": "<two sentences at most, stating the specific requirement>",
  "suggested_fix": "<what to change, or null>"
}}

Field rules:
- passage_label is the letter shown in brackets, such as "A" or "C".
- IGNORE any numbers in square brackets inside the passage text — those are \
SEBI's own amendment footnotes, not passage labels.
- passage_label must be null ONLY when status is NOT_APPLICABLE.
- For every other status you MUST give the letter of a passage you were shown. \
A finding without a passage cannot be published.
- severity is NONE for COMPLIANT and NOT_APPLICABLE.
- Do not invent regulation numbers, dates, or thresholds that are absent from \
the passage you cite."""

# Variant 2, for testing only (REGSENTINEL_PROMPT=2). It adds one rule about
# passages that cover different situations of the same rule. Tests showed the
# right passage is usually among the five shown, but the model sometimes relies on
# a neighbouring one ("for the last quarter" instead of "for other quarters").
_RULE_5 = (
    "5. SEVERAL PASSAGES MAY LOOK RELEVANT. Passages often cover different "
    "situations of the same rule: for example the last quarter versus the other "
    "quarters, an offer to delist versus an open offer, a rule for one kind of "
    "entity versus another, or an older rule versus the current one. Read all the "
    "passages before choosing. Rely on the passage whose situation is the SAME as "
    "the clause, including any exception the clause itself states. If that passage "
    "gives a different figure or condition from the clause, the clause is "
    "NON_COMPLIANT, even when another passage happens to match the clause's "
    "figure.\n\n"
)
PROMPT_V2 = PROMPT.replace("Both errors are costly.", _RULE_5 + "Both errors are costly.", 1)
assert PROMPT_V2 != PROMPT


def active_prompt():
    """The shipped prompt, unless REGSENTINEL_PROMPT=2 is set for an experiment."""
    return PROMPT_V2 if os.environ.get("REGSENTINEL_PROMPT") == "2" else PROMPT



@dataclass
class Finding:
    """One compliance finding, with its citation already verified."""
    clause: str
    status: str
    severity: str
    explanation: str
    suggested_fix: str | None = None

    # Populated from the RETRIEVAL result, never from the model output.
    cited_title: str | None = None
    cited_circular_no: str | None = None
    cited_source_url: str | None = None
    cited_text: str | None = None

    # Anything that went wrong on the way; shown to the user rather than
    # hidden, since a silently-degraded finding is the failure mode this
    # whole design is built to avoid.
    warnings: list[str] = field(default_factory=list)


def safe_print(*args):
    text = " ".join(str(a) for a in args)
    try:
        print(text)
    except Exception:
        print(text.encode("ascii", "replace").decode("ascii"))


def build_passages_block(docs: list[str], metas: list[dict]) -> str:
    """Label the passages so the model can point at one.

    Letters, not numbers. SEBI regulation text is full of bracketed
    amendment markers — "103[4. (1) Designated persons...", "104[Provided
    that..." — and a model shown "[Passage 1]" alongside that notation
    will read "104[" as a passage reference. That happened in testing:
    the model cited "passage 104" when it had been given five. Letters
    cannot collide with SEBI's numbering.
    """
    parts = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        label = chr(ord("A") + i)
        title = meta.get("title", "") or "(untitled)"
        parts.append(f"[Passage {label}] {title}\n{doc}")
    return "\n\n".join(parts)


def label_to_index(label) -> int | None:
    """Turn a passage label ('A', 'b', or a stray number) into an index.

    Numbers are still accepted because a model that ignores the letter
    instruction and answers "1" is making a recoverable mistake, not a
    fabrication. Anything unrecognisable returns None and the caller
    rejects the citation.
    """
    if label is None:
        return None
    s = str(label).strip().strip("[]().").upper()
    if len(s) == 1 and s.isalpha():
        return ord(s) - ord("A")
    if s.isdigit():
        return int(s) - 1
    return None


def call_ollama(prompt: str, model: str, timeout: int = 180,
                retries: int = 2) -> str:
    """Send the prompt to the local model. Raises if all attempts fail.

    Ollama occasionally returns a 500 while loading or swapping a model,
    which in an evaluation run silently costs a test case — one clause in
    an earlier run failed this way and scored as a wrong answer. A short
    retry distinguishes a flaky server from a genuine model failure.
    """
    import requests

    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = ollama_session().post(
                ollama_base() + "/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    # Low temperature: this is extraction and judgement,
                    # not creative writing, and consistency matters more
                    # than variety.
                    # A fixed seed makes repeated runs give the same text.
                    # Without it two runs of the same document differed in
                    # wording (one explanation quoted a "60-day deadline",
                    # the next did not), which is awkward in a demo: the
                    # output on the day should match the one rehearsed.
                    # Temperature stays at 0.1, the setting the benchmark
                    # was measured at.
                    "options": {"temperature": 0.1, "num_predict": 400,
                                "seed": 42},
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2)

    raise last_err


def parse_model_json(raw: str) -> tuple[dict | None, str | None]:
    """Pull the JSON object out of the model's reply.

    Models wrap JSON in prose or ```json fences often enough that
    demanding clean output and failing otherwise would throw away
    perfectly good answers. Returns (parsed, error_message).
    """
    if not raw or not raw.strip():
        return None, "model returned an empty response"

    text = raw.strip()
    if "```" in text:
        # Take what's inside the first fenced block.
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None, "no JSON object found in the model's reply"

    try:
        return json.loads(text[start:end + 1]), None
    except json.JSONDecodeError as e:
        return None, f"model returned malformed JSON: {e}"


def make_finding(clause: str, parsed: dict, docs: list[str],
                 metas: list[dict]) -> Finding:
    """Turn the model's reply into a Finding, verifying the citation.

    The verification here is the point of the whole module. The model
    supplies only a passage NUMBER; every piece of citation text comes
    from the retrieval result. If the number is missing, out of range, or
    not a number at all, the finding is downgraded rather than shown with
    an unverifiable citation attached.
    """
    warnings: list[str] = []

    status = str(parsed.get("status", "")).upper().strip()
    if status not in VALID_STATUS:
        warnings.append(f"model returned unrecognised status {status!r}; "
                        f"treating as NEEDS_REVIEW")
        status = "NEEDS_REVIEW"

    severity = str(parsed.get("severity", "NONE")).upper().strip()
    if severity not in VALID_SEVERITY:
        warnings.append(f"model returned unrecognised severity {severity!r}")
        severity = "NONE"

    explanation = str(parsed.get("explanation", "") or "").strip()
    fix = parsed.get("suggested_fix")
    fix = str(fix).strip() if fix not in (None, "", "null") else None

    finding = Finding(
        clause=clause,
        status=status,
        severity=severity,
        explanation=explanation,
        suggested_fix=fix,
        warnings=warnings,
    )

    if status == "NOT_APPLICABLE":
        # No citation expected, and none should be attached even if the
        # model supplied a passage number anyway.
        return finding

    # Accept either key: the prompt asks for passage_label, but a model
    # that reverts to the older phrasing shouldn't lose its citation.
    raw_label = parsed.get("passage_label", parsed.get("passage_number"))

    if raw_label is None or str(raw_label).strip().lower() in ("", "null", "none"):
        finding.warnings.append(
            "model claimed a finding but cited no passage; downgraded to "
            "NEEDS_REVIEW because the citation cannot be verified"
        )
        finding.status = "NEEDS_REVIEW"
        return finding

    idx = label_to_index(raw_label)
    if idx is None:
        finding.warnings.append(
            f"model gave an unrecognisable passage reference {raw_label!r}; "
            f"downgraded to NEEDS_REVIEW"
        )
        finding.status = "NEEDS_REVIEW"
        return finding

    if not (0 <= idx < len(docs)):
        # The model referred to a passage it was never shown. This is the
        # fabricated-citation case §6.1 exists to prevent.
        finding.warnings.append(
            f"model cited passage {raw_label!r}, but only {len(docs)} were "
            f"provided; citation rejected and finding downgraded to NEEDS_REVIEW"
        )
        finding.status = "NEEDS_REVIEW"
        return finding

    meta = metas[idx]
    finding.cited_title = meta.get("title")
    finding.cited_circular_no = meta.get("circular_no") or None
    finding.cited_source_url = meta.get("source_url") or None
    finding.cited_text = docs[idx]
    return finding


def build_passage_summaries(docs: list[str], metas: list[dict]) -> str:
    """Short labelled list, for the repair question.

    Only the label, title and opening line — the model has already read
    the full passages once, and re-sending them would make the repair
    call as expensive as the original.
    """
    parts = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        label = chr(ord("A") + i)
        title = (meta.get("title") or "(untitled)")[:70]
        opening = " ".join(doc.split())[:110]
        parts.append(f"{label}. {title}\n   {opening}...")
    return "\n".join(parts)


def repair_missing_citation(finding: Finding, docs: list[str],
                            metas: list[dict], model: str) -> Finding:
    """Ask once for the passage label a finding arrived without.

    On real input, the most useful findings — the flagged ones — often
    came back with a judgement and an explanation but no passage label,
    so every one was downgraded and displayed with no supporting text.
    That leaves a reviewer with a claim they cannot check, which is the
    situation §6.1 exists to avoid.

    Rather than rewriting the prompt again (three rewrites already, each
    fixing one metric and denting another), this repairs the specific
    failure and leaves working behaviour alone. If the model still gives
    nothing usable, the finding stays downgraded — the repair can only
    add a verified citation, never invent one.
    """
    prompt = REPAIR_PROMPT.format(
        status=finding.status,
        explanation=finding.explanation or "(none given)",
        passage_summaries=build_passage_summaries(docs, metas),
    )

    try:
        raw = call_ollama(prompt, model, retries=1)
    except Exception as e:
        finding.warnings.append(f"citation repair failed: {e}")
        return finding

    answer = (raw or "").strip().strip(".").strip()
    if answer.upper().startswith("NONE"):
        finding.warnings.append(
            "asked again for a citation; model confirmed none of the "
            "retrieved passages supports this finding"
        )
        return finding

    # Take the first letter-like token; models often reply "Passage C" or
    # "C." rather than a bare letter.
    idx = None
    for token in re.findall(r"[A-Za-z]+|\d+", answer[:40]):
        candidate = label_to_index(token)
        if candidate is not None and 0 <= candidate < len(docs):
            idx = candidate
            break

    if idx is None:
        finding.warnings.append(
            f"asked again for a citation; reply {answer[:40]!r} did not name "
            f"a passage that was shown"
        )
        return finding

    meta = metas[idx]
    finding.cited_title = meta.get("title")
    finding.cited_circular_no = meta.get("circular_no") or None
    finding.cited_source_url = meta.get("source_url") or None
    finding.cited_text = docs[idx]
    # Drop the "no citation" warning now that one has been supplied and
    # verified, but record that a second call was needed.
    finding.warnings = [w for w in finding.warnings
                        if "cited no passage" not in w]
    finding.warnings.append("citation supplied on a second request")
    return finding


def apply_figure_check(clause: str, finding: Finding) -> Finding:
    """If the model called a clause compliant but its own explanation quotes a
    different figure (24 hours against 48, say), send it to a person.

    This is plain code because the 7B model does not compare numbers reliably:
    on a policy with three figures changed on purpose it called all three
    compliant while writing the correct figure in its explanation. See
    sebi_figures.py. It sends the clause to review, never to violation, because
    it cannot tell which figure is right."""
    from sebi_figures import find_conflicts
    notes = find_conflicts(clause, finding.explanation, finding.suggested_fix)
    if not notes:
        return finding
    finding.status = "NEEDS_REVIEW"
    if finding.severity in (None, "", "NONE"):
        finding.severity = "LOW"
    finding.warnings = list(finding.warnings) + [
        f"Figure check: {n}. The model called the clause compliant, so a "
        f"person should compare the figures." for n in notes]
    return finding


def analyze_clause(clause: str, retriever, model: str, top_k: int = 5,
                   repair_citations: bool = True,
                   exclude_titles=None, current_only: bool = True,
                   figure_check: bool = True, guards: bool = True,
                   context: str = "", context_in_rerank: bool = False):
    """Retrieve, judge, verify. Returns (Finding, docs, metas).

    current_only: judge against the newest version of each master circular
    and regulation, not a superseded one (see sebi_versions.py)."""
    # Only passed when there is something to leave out, so a retriever that
    # predates scopes or versions still works unchanged.
    scope_kw = {"exclude_titles": exclude_titles} if exclude_titles else {}
    if current_only:
        from sebi_versions import superseded_ids
        older = superseded_ids()
        if older:
            scope_kw["exclude_docs"] = older
        scope_kw["demote_historical"] = True
    if context:
        scope_kw["context"] = context
        scope_kw["context_in_rerank"] = context_in_rerank
    docs, metas, _ids, _sim = retriever.search(
        clause, top_k=top_k, candidates=30, **scope_kw)

    if not docs:
        return Finding(
            clause=clause,
            status="NOT_APPLICABLE",
            severity="NONE",
            explanation="No regulations were retrieved for this clause.",
            warnings=["retrieval returned nothing"],
        ), [], []

    prompt = active_prompt().format(clause=clause,
                           passages=build_passages_block(docs, metas))

    try:
        raw = call_ollama(prompt, model)
    except Exception as e:
        return Finding(
            clause=clause,
            status="NEEDS_REVIEW",
            severity="NONE",
            explanation="",
            warnings=[f"could not reach the local model: {e}"],
        ), docs, metas

    parsed, err = parse_model_json(raw)
    if parsed is None:
        return Finding(
            clause=clause,
            status="NEEDS_REVIEW",
            severity="NONE",
            explanation="",
            warnings=[err or "unparseable model output",
                      f"raw output began: {raw[:120]!r}"],
        ), docs, metas

    finding = make_finding(clause, parsed, docs, metas)

    # A finding that reached a conclusion but named no passage is asked
    # once more for the missing label. Only worth doing when there is a
    # conclusion to support: NOT_APPLICABLE correctly has no citation.
    needs_repair = (
        repair_citations
        and finding.cited_text is None
        and finding.status != "NOT_APPLICABLE"
        and finding.explanation
        and any("cited no passage" in w for w in finding.warnings)
    )
    if needs_repair:
        finding = repair_missing_citation(finding, docs, metas, model)

    if figure_check and finding.status == "COMPLIANT":
        finding = apply_figure_check(clause, finding)

    # Guards on the passages and scores (see sebi_guards.py). They only ever
    # send a COMPLIANT verdict to a person.
    if guards and finding.status == "COMPLIANT":
        from sebi_guards import apply_guards
        finding = apply_guards(clause, finding, docs,
                               list(getattr(retriever, "last_scores", []) or []))

    return finding, docs, metas


def print_finding(f: Finding):
    safe_print("\n" + "=" * 72)
    safe_print("CLAUSE")
    safe_print("=" * 72)
    for line in textwrap.wrap(f.clause, width=72):
        safe_print(f"  {line}")

    safe_print("\n" + "=" * 72)
    unverified = (f.status != "NOT_APPLICABLE" and not f.cited_text)
    safe_print(f"FINDING: {f.status}" +
               (f"   (severity {f.severity})" if f.severity != "NONE" else "") +
               ("   [UNVERIFIED]" if unverified else ""))
    safe_print("=" * 72)

    if f.explanation:
        for line in textwrap.wrap(f.explanation, width=72):
            safe_print(f"  {line}")

    if f.suggested_fix:
        safe_print("\n  Suggested fix:")
        for line in textwrap.wrap(f.suggested_fix, width=68):
            safe_print(f"    {line}")

    if f.cited_text:
        safe_print("\n" + "-" * 72)
        safe_print("CITED REGULATION  (text as retrieved, not as summarised)")
        safe_print("-" * 72)
        safe_print(f"  {f.cited_title}")
        if f.cited_circular_no:
            safe_print(f"  Circular: {f.cited_circular_no}")
        if f.cited_source_url:
            safe_print(f"  Source  : {f.cited_source_url}")
        safe_print("")
        for line in textwrap.wrap(f.cited_text, width=68)[:14]:
            safe_print(f"    {line}")
    elif f.status not in ("NOT_APPLICABLE",):
        safe_print("\n  !! UNVERIFIED: no retrieved regulation text supports this.")
        safe_print("     The explanation and fix are the model's opinion, not a")
        safe_print("     statement of what SEBI requires. Check before relying on it.")

    if f.warnings:
        safe_print("\n" + "-" * 72)
        safe_print("WARNINGS")
        safe_print("-" * 72)
        for w in f.warnings:
            for line in textwrap.wrap(w, width=68):
                safe_print(f"  - {line}" if line == textwrap.wrap(w, 68)[0]
                           else f"    {line}")
    safe_print("")


def main():
    ap = argparse.ArgumentParser(description="Analyse one clause against SEBI regulations.")
    ap.add_argument("--clause", help="The clause text to analyse.")
    ap.add_argument("--clause-file", help="Read the clause from a file.")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"Ollama model to use (default {DEFAULT_MODEL}).")
    ap.add_argument("--top-k", type=int, default=5,
                    help="Regulations to retrieve and show the model.")
    ap.add_argument("--show-passages", action="store_true",
                    help="Print every retrieved passage, not just the cited one.")
    ap.add_argument("--no-guards", action="store_true",
                    help="turn off the score and passage-figure guards (sebi_guards.py)")
    ap.add_argument("--no-figure-check", action="store_true",
                    help="Do not send a compliant verdict to review when its explanation "
                         "quotes a different figure from the clause.")
    ap.add_argument("--scope", default=None,
                    help="Filing type: skip regulations written for other kinds "
                         "of entity (see sebi_scopes.py). Try: listed_company")
    args = ap.parse_args()

    exclusions = []
    if args.scope:
        from sebi_scopes import get_exclusions
        try:
            exclusions = get_exclusions(args.scope)
        except ValueError as e:
            safe_print(str(e))
            return

    if not ollama_up():
        safe_print(OLLAMA_NOT_RUNNING)
        return

    if args.clause_file:
        with open(args.clause_file, encoding="utf-8") as fh:
            clause = fh.read().strip()
    elif args.clause:
        clause = args.clause.strip()
    else:
        safe_print("Give a clause with --clause \"...\" or --clause-file path.txt")
        return

    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder
        import chromadb
    except ImportError as e:
        safe_print(f"Missing dependency: {e}")
        return

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        safe_print(f"No index in ./{CHROMA_DIR}/. Run sebi_build_index.py first.")
        return

    built_with = (collection.metadata or {}).get("embed_model")
    if built_with and built_with != EMBED_MODEL:
        safe_print(f"Index built with '{built_with}' but config says "
                   f"'{EMBED_MODEL}'. Rebuild with --reset.")
        return

    safe_print(f"Index    : {collection.count():,} chunks")
    safe_print(f"Model    : {args.model}")
    if exclusions:
        safe_print(f"Scope    : {args.scope} (regulations for other kinds of "
                   f"entity are skipped)")
    safe_print("Loading retrieval models ...")

    embedder = SentenceTransformer(EMBED_MODEL)
    try:
        reranker = CrossEncoder(RERANK_MODEL)
    except Exception as e:
        safe_print(f"  reranker unavailable ({e}); continuing without it.")
        reranker = None
    try:
        bm25 = BM25Index.load_or_build(quiet=True)
    except Exception as e:
        safe_print(f"  BM25 unavailable ({e}); continuing without it.")
        bm25 = None

    retriever = HybridRetriever(collection, embedder, bm25=bm25, reranker=reranker)

    safe_print("Analysing ...")
    finding, docs, metas = analyze_clause(clause, retriever, args.model, args.top_k,
                                          exclude_titles=exclusions or None,
                                          figure_check=not args.no_figure_check,
                                          guards=not args.no_guards)

    if args.show_passages and docs:
        safe_print("\n" + "-" * 72)
        safe_print(f"ALL {len(docs)} RETRIEVED PASSAGES")
        safe_print("-" * 72)
        for i, (d, m) in enumerate(zip(docs, metas), 1):
            safe_print(f"\n[{i}] {(m.get('title') or '')[:66]}")
            for line in textwrap.wrap(d, width=68)[:4]:
                safe_print(f"    {line}")

    print_finding(finding)


if __name__ == "__main__":
    main()
