"""
sebi_guards.py
==============
Two plain-code guards that run AFTER the model has answered, and only ever act on
a COMPLIANT verdict. Neither can make a clause look worse than "ask a person":
they send it to NEEDS_REVIEW with a reason, never to NON_COMPLIANT.

Both were calibrated on retrieval_dump.json (139 items), see analyze_dump.py.

1. SCORE GUARD  (the "no rule applies" problem)
   The tool used to cite the nearest-sounding passage even for a clause that no
   SEBI rule governs ("The Company shall maintain a visitors register": best
   passage scored 0.006, and the model still called it COMPLIANT).
     best reranker score < NO_RULE_BELOW   -> "no rule found"
     best reranker score < WEAK_BELOW      -> "weak match"
   On the dump, NO_RULE_BELOW = 0.05 hid 0 of 33 items known to have a rule and
   caught 6 of 8 known no-rule items. It sits in a thin gap (highest no-rule score
   caught 0.034, lowest known-rule score 0.078), and a low score can also mean
   retrieval missed a rule that exists, so the wording says "check by hand",
   not "not applicable".

2. PASSAGE FIGURE GUARD  (variant B)
   The model's own explanation is checked by sebi_figures.find_conflicts. This
   guard looks at the passages instead: if the clause states a number of days
   (say) and the passages the model was shown talk about days but NONE of them
   contain the clause's number, a person should look. On the dump it flagged 4 of
   67 COMPLIANT clauses; 2 of those were real, 1 was a repeat of a false alarm.
   The stricter variant that flags ANY different number caught the quarterly
   results miss but flagged 11 of 67, mostly unrelated numbers, so it is not used.

3. SAME-SUBJECT FIGURE GUARD  (variant C)
   Catches what B cannot: the right number sits in one passage (60 days, for the
   LAST quarter) while another passage about the same thing says something else
   (45 days, for the other quarters). It compares a clause sentence with a passage
   sentence only when they share at least SAME_SUBJECT_WORDS content words. On the
   dump it flagged 6 of 67 COMPLIANT clauses: 2 real (quarterly results; related
   party threshold) and about 3 clauses that were fine (two different deadlines
   in the same area). A flag costs a person a glance; a miss costs more.
"""
import re

from sebi_figures import describe, extract_quantities

NO_RULE_BELOW = 0.05
WEAK_BELOW = 0.50
PASSAGES_SEEN = 5
SAME_SUBJECT_WORDS = 5     # words a clause sentence and a passage sentence must share


def score_guard(finding, scores):
    if finding.status != "COMPLIANT" or not scores:
        return finding
    best = max(scores)
    if best >= WEAK_BELOW:
        return finding
    finding.status = "NEEDS_REVIEW"
    if finding.severity in (None, "", "NONE"):
        finding.severity = "LOW"
    if best < NO_RULE_BELOW:
        msg = (f"No rule found: the closest regulation text scored {best:.3f}, which is "
               f"very low. Either no SEBI rule governs this clause, or the search missed "
               f"it. The model called it compliant, so check by hand.")
        # The citation would only decorate a conclusion nothing supports, so drop it;
        # the report then shows the UNVERIFIED notice instead of a passage that
        # does not govern the clause.
        finding.cited_title = finding.cited_circular_no = None
        finding.cited_source_url = finding.cited_text = None
    else:
        msg = (f"Weak match: the closest regulation text scored {best:.2f} (a clear match "
               f"is usually above 0.9). The model called it compliant, so a person should "
               f"confirm that the cited text really governs this clause.")
    finding.warnings = list(finding.warnings) + [msg]
    return finding


# Minutes, hours, days and weeks are compared as hours, so "seven working days"
# is seen to differ from "48 hours" and "24 hours" is seen to equal "one day".
# (Months and years stay apart: "one month" and "thirty days" are not the same
# thing in SEBI's texts.)
_HOURS = {"minute": 1 / 60, "hour": 1.0, "day": 24.0, "week": 168.0}


def _canon(kind, value):
    if kind in _HOURS:
        return "time", round(value * _HOURS[kind], 4)
    return kind, value


def _group(quantities):
    """{canonical kind: {canonical value: (kind, value) as written}}"""
    out = {}
    for kind, value in quantities:
        ck, cv = _canon(kind, value)
        out.setdefault(ck, {}).setdefault(cv, (kind, value))
    return out


def _say(group):
    return ", ".join(describe(*group[cv]) for cv in sorted(group))


def passage_figure_notes(clause, passage_texts):
    ours = _group(extract_quantities(clause))
    if not ours:
        return []
    theirs = {}
    for t in passage_texts[:PASSAGES_SEEN]:
        for ck, vals in _group(extract_quantities(t or "")).items():
            for cv, orig in vals.items():
                theirs.setdefault(ck, {}).setdefault(cv, orig)
    notes = []
    for ck, mine in ours.items():
        seen = theirs.get(ck)
        if seen and not (set(mine) & set(seen)):
            shown = {cv: seen[cv] for cv in sorted(seen)[:6]}
            notes.append((ck,
                f"the clause says {_say(mine)}, but none of the retrieved passages "
                f"mention that figure (they say {_say(shown)})"))
    return notes


_STOP = set("the a an of to in on at by for and or shall be is are as with that this such any each "
            "from than other not its it which within after before under per cent days day hours hour "
            "months month years year working trading calendar".split())


def _words(sentence):
    return {w for w in re.findall(r"[a-z]{4,}", sentence.lower()) if w not in _STOP}


def _sentences(text):
    return [t for t in re.split(r"(?<=[.;:])\s+", text or "") if t.strip()]


def same_subject_notes(clause, passage_texts, min_overlap=SAME_SUBJECT_WORDS):
    """One note per kind of figure, listing every other number found in
    passage sentences about the same subject."""
    csent = [(_words(s), _group(extract_quantities(s))) for s in _sentences(clause)]
    csent = [c for c in csent if c[1]]
    found = {}                                   # (kind, clause values) -> {value: as written}
    for text in passage_texts[:PASSAGES_SEEN]:
        for ps in _sentences(text):
            pq = _group(extract_quantities(ps))
            if not pq:
                continue
            pw = _words(ps)
            for cw, cq in csent:
                if len(cw & pw) < min_overlap:
                    continue
                for ck, mine in cq.items():
                    theirs = pq.get(ck)
                    if theirs and not (set(mine) & set(theirs)):
                        slot = found.setdefault((ck, tuple(sorted(mine)), tuple(mine.values())), {})
                        slot.update(theirs)
    notes = []
    for (ck, _mv, mine_orig), theirs in found.items():
        mine = {cv: o for cv, o in zip(_mv, mine_orig)}
        shown = {cv: theirs[cv] for cv in sorted(theirs)[:5]}
        notes.append((ck, f"the clause says {_say(mine)}, but passages about the same "
                          f"subject say {_say(shown)}"))
    return notes


def passage_figure_guard(clause, finding, docs):
    if finding.status != "COMPLIANT":
        return finding
    b_notes = passage_figure_notes(clause, docs)
    seen_kinds = {k for k, _ in b_notes}
    c_notes = [(k, t) for k, t in same_subject_notes(clause, docs) if k not in seen_kinds]
    notes = [t for _k, t in b_notes + c_notes]
    if not notes:
        return finding
    finding.status = "NEEDS_REVIEW"
    if finding.severity in (None, "", "NONE"):
        finding.severity = "LOW"
    finding.warnings = list(finding.warnings) + [
        f"Figure check: {n}. The model called the clause compliant, so a person "
        f"should compare the figures." for n in notes]
    return finding


def apply_guards(clause, finding, docs, scores):
    finding = score_guard(finding, scores)
    return passage_figure_guard(clause, finding, docs)
