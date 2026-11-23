# RegSentinel

RegSentinel is a compliance checker for SEBI regulations that runs fully on your own laptop. You upload an internal policy (PDF or DOCX). It splits the policy into clauses, finds the matching SEBI rule for each clause, and tells you whether the clause looks **compliant**, **non-compliant**, or **needs review**. Every verdict comes with a citation from the real SEBI text.

No document leaves the machine. After set-up, the whole check works offline.

This is our final-year B.Tech capstone project (MIT-WPU, Group 32).
Team: Harshit Srivastava, Karthik Awaradi, Chetany Jain, Saurabh Kumar.
Guide: Dr. Anusha Pai.

![Pipeline](docs/pipeline.png)

## How it works

**Phase 1: set-up (once, needs internet)**

1. `sebi_scraper.py` downloads SEBI circulars, master circulars, regulations and other documents (Selenium, BeautifulSoup, requests).
2. `sebi_extract_text.py` reads the PDFs with pdfplumber and cuts the text into chunks (66,829 chunks from 2,210 readable files).
3. `sebi_generate_training_data.py` uses a local LLM (qwen2.5:7b through Ollama) to write a question for each chunk. Look-alike wrong chunks are added as hard negatives.
4. `sebi_finetune_embeddings.py` fine-tunes the search model BGE-base-en-v1.5 on those pairs (sentence-transformers, MultipleNegativesRankingLoss).
5. `sebi_build_index.py` builds a ChromaDB vector index and a BM25 keyword index.

**Phase 2: checking a document (offline, every upload)**

6. `sebi_api.py` (FastAPI) takes the upload. `sebi_parse_document.py` splits it into clauses and keeps only clauses with a duty word (shall, must, etc.).
7. `sebi_retriever.py` searches with BGE (meaning) and BM25 (words), merges the lists with Reciprocal Rank Fusion, applies filters (`sebi_scopes.py`, `sebi_versions.py`), and re-ranks with bge-reranker-base. The best 5 passages go to the judge.
8. `sebi_analyze.py` asks qwen2.5:7b (Ollama, temperature 0.1, fixed seed) for a verdict. The model picks a passage letter, and our code copies the citation from that passage, so the model cannot invent a citation.
9. `sebi_guards.py` and `sebi_figures.py` double-check every COMPLIANT answer (low match score, mismatching numbers, different subject). If there is doubt, the clause goes to NEEDS_REVIEW. The tool never turns doubt into NON_COMPLIANT.
10. `sebi_run_document.py` and `sebi_service.py` run all clauses as a background job and save the findings in SQLite.
11. The review page lets a person confirm each finding or mark it a false alarm. The report can be exported as HTML or CSV.
12. `sebi_offline.py` and `sebi_offline_check.py` keep the app local-only (localhost only, upload header check, 25 MB limit, CSV formula protection).

## Set-up

You need Python 3.10+ and [Ollama](https://ollama.com).

**1. Get the code.** On this page click **Code, then Download ZIP**, and unzip it.

**2. Get the knowledge base.** The search indexes are too big for GitHub, so they are shared as one zip:

[Download the knowledge base (Google Drive)](https://drive.google.com/file/d/1QwVeLG-oS1NaBoDmj4dRuYEO0qh-7BBt/view?usp=sharing)

Google may say it cannot scan the file for viruses. Click **Download anyway**. Unzip it, and copy everything inside it into the project folder, next to `sebi_api.py`. You should then see `chroma_db`, `bm25_index.pkl` and `sebi_chunks.jsonl` (and a `models` folder, if the zip has one) in the same place as the `.py` files.

**3. Check the search model.** Open `sebi_config.py`. The `EMBED_MODEL` line must say `models/bge-sebi/final`. This is the fine-tuned model that came in the knowledge-base zip, so the `models` folder must sit next to `sebi_api.py`. If it says something else, the app still runs but searches badly and shows no error.

**4. Install the packages and the AI model.**

```bash
pip install -r requirements.txt
pip install -r requirements-app.txt
ollama pull qwen2.5:7b
```

The first run needs internet once, to download the BGE re-ranker. The qwen model is a few GB, and the computer needs about 8 GB of free RAM.

Phase 1 (rebuilding everything from scratch) needs `requirements-step2.txt`, `requirements-step3.txt`, `requirements-finetune.txt` and Google Chrome for the scraper. You do not need it to run the app.

## Run

```bash
python sebi_api.py
```

Open http://127.0.0.1:8000, upload a policy, and read the findings. Sample policies with known mistakes are in `seeded_policy*.docx`, with their answer keys in `seeded_policy*_key.json`.

## Results we measured

| Test | Result |
|---|---|
| Clause benchmark (17 clauses) | 88% correct (15 of 17) |
| Search test (20 questions) | recall@5 70%, MRR 0.520 |
| Seeded policies | 17 of 18 planted errors found, 0 false violations |
| Citations | 13 of 14 verified |
| Speed | about 7 to 15 seconds per clause |
| Offline check | PASS |

Test files: `sebi_eval_retrieval.py`, `sebi_clause_testset.py`, `score_seeded.py`, `run_and_score.py`, `check_figures.py`, `sebi_offline_check.py`.

## Limitations

- The test sets are small, so the percentages have wide error ranges.
- The fine-tuning gain was not proven on our 20-question test.
- A rule that is reversed without changing a number can be missed.
- Sometimes the label is right but the reason is wrong.
- Some correct clauses that contain figures are sent to review.
- A document takes minutes, not seconds.
- 19 scanned SEBI documents are not in the knowledge base. `sebi_ocr_gemini.py` can OCR them but is not joined to the pipeline.
- The knowledge base is current only up to 28 August 2026 and is updated by hand.
- It is a study aid, not legal advice.
