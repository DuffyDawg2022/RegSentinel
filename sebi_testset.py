"""
sebi_testset.py
===============
Labelled queries for evaluating retrieval quality (design doc §6.2).

GROUND TRUTH IS A CHUNK ID, NOT A PHRASE.
  Three earlier attempts labelled correctness by searching for a phrase.
  Each failed differently: phrases that spanned PDF line breaks and so
  matched nothing; phrases like "Investor Protection Fund" that matched
  114 different chunks; phrases that only appeared in repealed text
  ("Prior to the substitution, the provision read as under"). Tuning
  against those labels measured very little.

  Every query below was written the other way round: a chunk was read
  first, then a question written for it, then that chunk's id recorded.
  A hit means the system found THAT passage — not something in the same
  document, not something on a related topic.

QUERIES ARE PARAPHRASED ON PURPOSE.
  They avoid the source's own wording, because matching "how long does a
  company have to complete a preferential allotment" to "shall be
  completed within a period of twelve months from the date of passing of
  the special resolution" tests meaning. Repeating the source's words
  back at it tests nothing.

MAINTENANCE:
  Add a case whenever you find a query the system handles badly. Run
  sample_for_testset.py to pull more candidate chunks, read them, and
  write questions against what they actually say.
"""

TEST_QUERIES = [
    # ---------- Industry Standards Forum ----------
    {
        "query": "how many deputy chairpersons can an industry standards forum have",
        "correct_chunk_ids": ["Industry_Standards_Recognition_Manual_chunk7"],
        "note": "ISF vice-chairperson limit (max three)",
        "difficulty": "medium",
    },
    {
        "query": "what is the permitted size of an industry standards forum committee",
        "correct_chunk_ids": ["Industry_Standards_Recognition_Manual_chunk4"],
        "note": "ISF membership 7-15 members",
        "difficulty": "medium",
    },

    # ---------- Advisory ----------
    {
        "query": "does an informal conversation with a SEBI official count as regulatory permission",
        "correct_chunk_ids": ["Advisory_on_Communication_with_SEBI_Officials_chunk1"],
        "note": "Communication is not approval unless explicitly given in writing",
        "difficulty": "hard",
    },

    # ---------- Commodity exchanges ----------
    {
        "query": "what market share must a regional commodity exchange maintain to avoid being shut down",
        "correct_chunk_ids": ["CIR_CDMRD_DEA_01_2016_chunk2"],
        "note": "5% nation-wide share; exit if missed two consecutive years",
        "difficulty": "medium",
    },

    # ---------- General orders ----------
    {
        "query": "what happens to an IPO application when the company is already under investigation",
        "correct_chunk_ids": [
            "SEBI_Issuing_Observations_On_Draft_Offer_Documents_Pending_Regulatory_Actions_Order_2020_chunk2"
        ],
        "note": "Observations kept in abeyance for thirty days",
        "difficulty": "hard",
    },

    # ---------- Municipal bonds ----------
    {
        "query": "how far back must a city disclose its loans when issuing bonds",
        "correct_chunk_ids": [
            "Guidance_Note_on_SEBI_Issue_and_Listing_of_Municipal_Debt_Securities_Regulations_2015_chunk7"
        ],
        "note": "Three years of borrowings and grants in the offer document",
        "difficulty": "hard",
    },

    # ---------- Whistleblower rewards ----------
    {
        "query": "which pot of money pays a whistleblower who helps SEBI recover dues",
        "correct_chunk_ids": [
            "Securities_and_Exchange_Board_of_India_Grant_of_Reward_to_Informant_under_Recovery_Proceedings_Guidelines_2023_chunk17"
        ],
        "note": "Reward paid from the Investor Protection and Education Fund",
        "difficulty": "hard",
    },
    {
        "query": "can an informant challenge SEBI's decision on their reward in court",
        "correct_chunk_ids": [
            "Securities_and_Exchange_Board_of_India_Grant_of_Reward_to_Informant_under_Recovery_Proceedings_Guidelines_2023_chunk12"
        ],
        "note": "Reward is ex-gratia and not open to challenge before any court",
        "difficulty": "hard",
    },

    # ---------- Informal guidance ----------
    {
        "query": "from what date does the new informal guidance scheme replace the old one",
        "correct_chunk_ids": [
            "Securities_and_Exchange_Board_of_India_Informal_Guidance_Scheme_2025_chunk0"
        ],
        "note": "In force 1 December 2025; 2003 Scheme ceases from that date",
        "difficulty": "medium",
    },

    # ---------- ESG rating providers ----------
    {
        "query": "can a rating agency give a fresh score to a company that refuses to cooperate",
        "correct_chunk_ids": ["Master_Circular_for_ESG_Rating_Providers_ERPs_chunk48"],
        "note": "No new ratings while non-cooperative for 12 continuous months",
        "difficulty": "hard",
    },

    # ---------- Derivatives margins ----------
    {
        "query": "extra margin charged on rupee dollar futures positions",
        "correct_chunk_ids": ["Master_circular_for_Exchange_Traded_Derivatives_chunk120"],
        "note": "Extreme loss margin 1% USD-INR, 0.3% EUR-INR, 0.5% GBP-INR, 0.7% JPY-INR",
        "difficulty": "medium",
    },

    # ---------- Takeovers ----------
    {
        "query": "can a bidder offload target company shares while its open offer is running",
        "correct_chunk_ids": [
            "Securities_and_Exchange_Board_of_India_Substantial_Acquisition_of_Shares_and_Takeovers_Regulations_2011_Last_amended_on_December_5_2025_chunk181"
        ],
        "note": "Acquirer shall not sell target shares during the offer period",
        "difficulty": "hard",
    },

    # ---------- Exchange governance ----------
    {
        "query": "how many senior executives must an exchange appoint below the managing director",
        "correct_chunk_ids": [
            "Securities_Contracts_Regulation_Stock_Exchanges_and_Clearing_Corporations_Regulations_2018_Last_amended_on_November_22_2025_chunk101"
        ],
        "note": "Two executive directors as KMP heading Verticals 1 and 2",
        "difficulty": "hard",
    },

    # ---------- Securitised debt ----------
    {
        "query": "smallest amount a qualified buyer can be allotted in security receipts",
        "correct_chunk_ids": [
            "Securities_and_Exchange_Board_of_India_Issue_and_Listing_of_Securitised_Debt_Instruments_and_Security_Receipts_Regulations_2008_Last_amended_on_July_0_chunk126"
        ],
        "note": "Minimum allotment Rs. 10 lakhs; valuation under three months old",
        "difficulty": "hard",
    },

    # ---------- Appeals procedure ----------
    {
        "query": "paperwork a lawyer must produce before arguing an appeal on someone's behalf",
        "correct_chunk_ids": ["SEBI_Appeal_to_Central_Government_Rules_1993_chunk6"],
        "note": "Authorisation document filed before the hearing commences",
        "difficulty": "hard",
    },

    # ---------- Companies rules ----------
    {
        "query": "deadline to finish issuing shares after members approve a preferential issue",
        "correct_chunk_ids": ["Companies_Share_Capital_and_debentures_Rules_2014_chunk57"],
        "note": "Within twelve months of the special resolution",
        "difficulty": "medium",
    },

    # ---------- SEBI leadership ----------
    {
        "query": "who sits on the panel that picks SEBI's chairman",
        "correct_chunk_ids": [
            "SEBI_Terms_and_Conditions_of_Service_of_Chairman_and_Members_Rules_1992_chunk4"
        ],
        "note": "Search-cum-Selection Committee chaired by the Cabinet Secretary",
        "difficulty": "medium",
    },

    # ---------- Gazette notification ----------
    {
        "query": "what business is the AMC repo clearing company restricted to",
        "correct_chunk_ids": ["Gazette_notification_-_AMC_Repo_Clearing_Limited_chunk2"],
        "note": "Only clearing and settling repo and reverse repo in debt securities",
        "difficulty": "medium",
    },

    # ---------- Recovery powers ----------
    {
        "query": "what can SEBI seize if someone refuses to pay a penalty",
        "correct_chunk_ids": [
            "Depositories_Act_1996_as_amended_by_the_International_Financial_Services_Centres_Authority_Act_2019_w.e.f._October_01_2020_chunk39"
        ],
        "note": "Recovery Officer certificate; attachment and sale of movable property",
        "difficulty": "hard",
    },

    # ---------- Certification ----------
    {
        "query": "exam an alternative investment fund manager's key staff have to pass",
        "correct_chunk_ids": [
            "Notification_under_Securities_and_Exchange_Board_of_India_Certification_of_Associated_Persons_in_the_Securities_Markets_Regulations_2007-_Alternative__chunk3"
        ],
        "note": "NISM Series-XIX-C or XIX-D certification",
        "difficulty": "medium",
    },

    # ---------- Out-of-domain controls ----------
    # No correct answer exists. Vector search always returns its nearest
    # neighbours regardless, so these are not scored on recall — they
    # show whether similarity separates nonsense from real questions.
    {
        "query": "how do I renew my driving licence in Maharashtra",
        "correct_chunk_ids": [],
        "note": "Out-of-domain control",
        "expect_no_answer": True,
        "difficulty": "control",
    },
    {
        "query": "best chocolate cake recipe",
        "correct_chunk_ids": [],
        "note": "Out-of-domain control",
        "expect_no_answer": True,
        "difficulty": "control",
    },
]


def acceptable_ids(case: dict) -> set[str]:
    """Chunk ids that count as a correct answer for this query.

    Usually one. A set is used because a provision occasionally spans two
    consecutive chunks, in which case either is a legitimate hit and
    insisting on one would penalise the system for a chunking artefact
    rather than a retrieval failure.
    """
    return set(case.get("correct_chunk_ids") or [])
