"""
run_and_score.py
================
Runs a test policy and scores it against its key in ONE command, and saves the
score to a file named after the policy and the prompt.

  python run_and_score.py seeded_policy_4.docx seeded_policy_4_key.json
  python run_and_score.py seeded_policy_4.docx seeded_policy_4_key.json --prompt 2

--prompt 1 is the shipped prompt (the default). --prompt 2 adds one rule about
passages that cover different situations of the same rule (see sebi_analyze.py).
Needs Ollama running. About two minutes for a 12-clause policy.
"""
import argparse
import contextlib
import io
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("document")
    ap.add_argument("key")
    ap.add_argument("--prompt", choices=["1", "2"], default="1")
    ap.add_argument("--scope", default="listed_company")
    args = ap.parse_args()

    # Must be set before the analysis code reads it.
    if args.prompt == "2":
        os.environ["REGSENTINEL_PROMPT"] = "2"
    else:
        os.environ.pop("REGSENTINEL_PROMPT", None)

    import sebi_run_document as rd
    import score_seeded

    print(f"Prompt variant {args.prompt}; scope {args.scope}\n")
    rd.run(args.document, rd.DEFAULT_MODEL, False, 5, args.scope)

    conn = rd.connect()
    row = conn.execute("SELECT id, status FROM analyses ORDER BY started_at DESC LIMIT 1").fetchone()
    if not row or row[1] != "done":
        sys.exit("\nThe run did not finish, so there is nothing to score. Read the messages above.")
    job = row[0]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        score_seeded.main([job, "--key", args.key])
    text = buf.getvalue()
    print("\n" + text)

    stem = os.path.splitext(os.path.basename(args.document))[0]
    out = f"result_{stem}_prompt{args.prompt}.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"Prompt variant {args.prompt}, job {job}\n\n{text}")
    print(f"Saved: {out}   (job {job})")


if __name__ == "__main__":
    main()
