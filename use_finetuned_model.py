"""
use_finetuned_model.py
======================
Point the project at the fine-tuned embedding model (or back at the
original one) by editing the EMBED_MODEL line in sebi_config.py.

Why a script instead of editing by hand: the edit has to be saved exactly,
and a missed save leaves the project quietly using the old model, so a
rebuilt index measures nothing new. This script makes the change, reads the
file back, and prints what it now says.

USAGE (run inside the sebi_scraper folder):
    python use_finetuned_model.py            # switch to models/bge-sebi/final
    python use_finetuned_model.py --base     # switch back to BAAI/bge-base-en-v1.5

A copy of the original is kept as sebi_config.py.bak the first time.
"""
import os
import re
import shutil
import sys

CONFIG = "sebi_config.py"
FINE = "models/bge-sebi/final"
BASE = "BAAI/bge-base-en-v1.5"
WEIGHTS = os.path.join("models", "bge-sebi", "final", "model.safetensors")


def main():
    target = BASE if "--base" in sys.argv else FINE

    if not os.path.exists(CONFIG):
        print(f"Can't find {CONFIG} here. Open Command Prompt inside the")
        print("sebi_scraper folder and run this again.")
        return

    # Never point the project at a model folder that isn't there.
    if target == FINE and not os.path.exists(WEIGHTS):
        print(f"Can't find {WEIGHTS}.")
        print("The fine-tuned model has to be unzipped into this folder first,")
        print("so that models\\bge-sebi\\final\\model.safetensors exists.")
        return

    # newline="" keeps the file's own line endings exactly as they were.
    with open(CONFIG, encoding="utf-8", newline="") as f:
        text = f.read()

    pattern = re.compile(r'^EMBED_MODEL\s*=\s*"[^"]*"', re.M)
    if not pattern.search(text):
        print("Couldn't find a line starting with  EMBED_MODEL = \"...\"")
        print("in sebi_config.py, so nothing was changed.")
        return

    new_text = pattern.sub(f'EMBED_MODEL = "{target}"', text, count=1)

    if new_text == text:
        print("Already set; nothing to change.")
    else:
        if not os.path.exists(CONFIG + ".bak"):
            shutil.copyfile(CONFIG, CONFIG + ".bak")
        with open(CONFIG, "w", encoding="utf-8", newline="") as f:
            f.write(new_text)
        print("Changed.")

    # Read it back from disk rather than trusting what we just wrote.
    with open(CONFIG, encoding="utf-8") as f:
        for line in f:
            if line.startswith("EMBED_MODEL"):
                print("sebi_config.py now says:", line.strip())
                break

    if target == FINE:
        print("\nNext:  python sebi_build_index.py --reset")
    else:
        print("\nNote: the index must match this model. If you rebuilt it with")
        print("the fine-tuned model, restore chroma_db_backup or rebuild again.")


if __name__ == "__main__":
    main()
