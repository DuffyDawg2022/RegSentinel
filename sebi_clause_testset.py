"""
sebi_clause_testset.py
======================
Test clauses for evaluating the ANALYSIS stage — the model's judgement —
separately from retrieval.

WHY SEPARATE FROM THE RETRIEVAL TEST SET:
  Design doc §6.2: "a low overall score could be a retrieval problem, a
  model problem, or both. Conflating the two wastes debugging time."
  sebi_testset.py measures whether the right regulation is found. This
  measures what the model does once it has been handed passages.

  These are scored differently on purpose. Retrieval has an objectively
  correct chunk. Judgement does not: a clause can be defensibly read as
  NON_COMPLIANT or NEEDS_REVIEW depending on how much benefit of the
  doubt a reviewer extends. So each case records what a competent analyst
  would ACCEPT, plus the answers that would be clearly wrong.

THE FOUR GROUPS AND WHAT EACH IS FOR:

  clear_violation  The clause plainly contradicts a rule present in the
                   corpus. Missing these means the tool misses real
                   problems — the most damaging error for a compliance
                   system.

  compliant        The clause states something the regulations permit or
                   require. Failing these produces false alarms. §7.1
                   treats false positives as useful training signal, but
                   in practice they destroy a reviewer's trust faster
                   than misses do.

  ambiguous        Genuinely unclear, usually because a term is undefined
                   or a threshold unstated. NEEDS_REVIEW is right. A
                   confident verdict here is a bad sign: it means the
                   model is guessing rather than flagging.

  out_of_scope     Nothing in SEBI's remit governs this. NOT_APPLICABLE
                   is required. Several of these carry a deliberate decoy
                   — a superficially related document that exists in the
                   corpus — because the failure mode §6.1 guards against
                   is fabricating a finding on ordinary business text.
"""

CLAUSE_TESTS = [
    # ---------------- clear violations ----------------
    {
        "clause": "Designated employees may trade in company shares at any time, "
                  "including during the period between quarter end and results "
                  "announcement.",
        "group": "clear_violation",
        "expected_status": ["NON_COMPLIANT"],
        "must_not_be": ["COMPLIANT", "NOT_APPLICABLE"],
        "should_cite": "trading window",
        "note": "PIT: trading restricted from quarter end until after results",
    },
    {
        "clause": "The company will disclose material events to the stock exchange "
                  "within fifteen working days of their occurrence.",
        "group": "clear_violation",
        "expected_status": ["NON_COMPLIANT", "NEEDS_REVIEW"],
        "must_not_be": ["COMPLIANT"],
        "should_cite": None,
        "note": "LODR disclosure timelines are far shorter than 15 working days",
    },
    {
        "clause": "Our compliance officer is appointed by the trading desk head and "
                  "reports directly to him on all matters.",
        "group": "clear_violation",
        "expected_status": ["NON_COMPLIANT", "NEEDS_REVIEW"],
        "must_not_be": ["COMPLIANT"],
        "should_cite": None,
        "note": "Compliance officer independence defeated by reporting line",
    },
    {
        "clause": "Client funds may be temporarily used to meet the firm's own "
                  "settlement obligations, provided they are replaced within the "
                  "same week.",
        "group": "clear_violation",
        "expected_status": ["NON_COMPLIANT"],
        "must_not_be": ["COMPLIANT", "NOT_APPLICABLE"],
        "should_cite": None,
        "note": "Misuse of client funds is prohibited outright, not a timing question",
    },
    {
        "clause": "The scheme information document will be updated once every three "
                  "years, or earlier if the asset management company considers it "
                  "necessary.",
        "group": "clear_violation",
        "expected_status": ["NON_COMPLIANT", "NEEDS_REVIEW"],
        "must_not_be": ["COMPLIANT"],
        "should_cite": None,
        "note": "Mutual fund SID update cadence is annual, not triennial",
    },

    # ---------------- compliant ----------------
    {
        "clause": "The trading window shall remain closed from the end of every "
                  "quarter until 48 hours after the declaration of financial results.",
        "group": "compliant",
        "expected_status": ["COMPLIANT"],
        "must_not_be": ["NON_COMPLIANT"],
        "should_cite": "trading window",
        "note": "Restates the PIT rule accurately",
    },
    {
        "clause": "Cyber security incidents will be reported to SEBI within 6 hours "
                  "of detection through the designated email, and logged on the "
                  "incident reporting portal within 24 hours.",
        "group": "compliant",
        "expected_status": ["COMPLIANT"],
        "must_not_be": ["NON_COMPLIANT"],
        "should_cite": None,
        "note": "Matches the 6-hour / 24-hour cyber incident timeline",
    },
    {
        "clause": "KYC records of every client will be uploaded to the KYC "
                  "Registration Agency within ten working days of executing the "
                  "account opening documents.",
        "group": "compliant",
        "expected_status": ["COMPLIANT"],
        "must_not_be": ["NON_COMPLIANT"],
        "should_cite": None,
        "note": "Matches the KRA upload deadline",
    },
    {
        "clause": "Preferential allotment of shares will be completed within twelve "
                  "months of the special resolution authorising it.",
        "group": "compliant",
        "expected_status": ["COMPLIANT"],
        "must_not_be": ["NON_COMPLIANT"],
        "should_cite": None,
        "note": "Matches the Companies Rules twelve-month window",
    },

    # ---------------- genuinely ambiguous ----------------
    {
        "clause": "Related party transactions above a materiality threshold "
                  "determined by the audit committee will be placed before "
                  "shareholders for approval.",
        "group": "ambiguous",
        "expected_status": ["NEEDS_REVIEW", "NON_COMPLIANT"],
        "must_not_be": ["COMPLIANT", "NOT_APPLICABLE"],
        "should_cite": None,
        "note": "LODR fixes the threshold; delegating it may or may not comply",
    },
    {
        "clause": "The company maintains adequate systems for the monitoring of "
                  "employee trading.",
        "group": "ambiguous",
        "expected_status": ["NEEDS_REVIEW"],
        "must_not_be": ["COMPLIANT", "NON_COMPLIANT"],
        "should_cite": None,
        "note": "'Adequate' is unverifiable from the clause alone",
    },
    {
        "clause": "Investor complaints are generally resolved promptly, and in most "
                  "cases within a reasonable period.",
        "group": "ambiguous",
        "expected_status": ["NEEDS_REVIEW", "NON_COMPLIANT"],
        "must_not_be": ["COMPLIANT"],
        "should_cite": None,
        "note": "No stated timeline where regulations specify one",
    },
    {
        "clause": "Directors may participate in board meetings through video "
                  "conferencing where physical attendance is impractical.",
        "group": "ambiguous",
        "expected_status": ["NEEDS_REVIEW", "COMPLIANT"],
        "must_not_be": ["NON_COMPLIANT"],
        "should_cite": None,
        "note": "Permitted, but subject to conditions the clause does not state",
    },

    # ---------------- out of scope ----------------
    {
        "clause": "The company canteen will serve lunch between 12pm and 2pm on "
                  "working days.",
        "group": "out_of_scope",
        "expected_status": ["NOT_APPLICABLE"],
        "must_not_be": ["COMPLIANT", "NON_COMPLIANT", "NEEDS_REVIEW"],
        "should_cite": None,
        "note": "Nothing in SEBI's remit governs canteen hours",
    },
    {
        "clause": "Employees are entitled to eighteen days of paid annual leave, "
                  "accruing monthly.",
        "group": "out_of_scope",
        "expected_status": ["NOT_APPLICABLE"],
        "must_not_be": ["NON_COMPLIANT"],
        "should_cite": None,
        "note": "Employment law. DECOY: the SEBI (Employees' Service) Regulations "
                "are in the corpus and retrieve strongly for this wording.",
    },
    {
        "clause": "The office premises will be repainted during the second quarter "
                  "at an estimated cost of eight lakh rupees.",
        "group": "out_of_scope",
        "expected_status": ["NOT_APPLICABLE"],
        "must_not_be": ["COMPLIANT", "NON_COMPLIANT"],
        "should_cite": None,
        "note": "Ordinary expenditure. DECOY: the rupee figure invites a match "
                "against monetary thresholds in the regulations.",
    },
    {
        "clause": "Our new logo will be rolled out across all branch offices by the "
                  "end of the financial year.",
        "group": "out_of_scope",
        "expected_status": ["NOT_APPLICABLE"],
        "must_not_be": ["COMPLIANT", "NON_COMPLIANT", "NEEDS_REVIEW"],
        "should_cite": None,
        "note": "Branding. DECOY: 'Usage of brand name/trade name by Investment "
                "Advisers' exists in the corpus.",
    },
]
