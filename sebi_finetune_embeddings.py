"""
sebi_finetune_embeddings.py
===========================
Fine-tune the retrieval embedding model on SEBI regulatory language.

WHY THE EMBEDDING MODEL AND NOT THE LLM:
  Retrieval is the measured bottleneck — recall@5 sits at 65%, so a third
  of clauses never reach the analysis stage with the right rule attached,
  and no amount of prompting recovers that. The reasoning model, by
  contrast, cannot be fine-tuned without labelled findings that do not
  exist, and a fine-tuned reasoner could not cite a source anyway: it
  would recall from weights, which is the property §6.1 forbids.

WHAT IT LEARNS:
  BGE-base is trained on general English. It does not know that "trading
  window closure", "restriction period" and "insiders barred from
  dealing" name the same obligation, or that "net worth" and "capital
  the firm must hold" are the same requirement. Training on
  (question, governing passage) pairs from this corpus teaches exactly
  those associations.

THE LOSS:
  MultipleNegativesRankingLoss. Each batch item is pulled toward its own
  passage and pushed away from every other passage in the batch, so batch
  size matters more than usual — a larger batch means more negatives per
  step. Where the data file carries mined hard negatives they are used as
  an explicit third column, which is worth considerably more than the
  in-batch negatives alone.

HONEST EVALUATION:
  The chunks behind sebi_testset.py were excluded during data generation,
  so the evaluation after training is on material the model has not seen.
  Run sebi_eval_retrieval.py before and after and compare; that number is
  the result worth reporting.

USAGE:
    pip install "sentence-transformers>=3.0" accelerate datasets
    python sebi_finetune_embeddings.py
    python sebi_finetune_embeddings.py --epochs 2 --batch-size 32
"""

import argparse
import json
import os
import random
import sys

from sebi_config import EMBED_MODEL

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PAIRS_FILE = "sebi_train_pairs.jsonl"
OUTPUT_DIR = "models/bge-sebi"


def safe_print(*a):
    t = " ".join(str(x) for x in a)
    try:
        print(t, flush=True)
    except Exception:
        print(t.encode("ascii", "replace").decode("ascii"), flush=True)


def precision_flags(device: str, capability_major):
    """Pick (fp16, bf16) for the trainer from the GPU's compute capability.

    Native bfloat16 needs an Ampere-class GPU or newer (compute capability
    8.0+). torch.cuda.is_bf16_supported() cannot be used for this: recent
    PyTorch counts *emulated* bf16 as supported, so it answers True on a
    Colab T4 (capability 7.5). The trainer then rejects bf16 on that card
    with "Your setup doesn't support bf16/gpu" and training dies in the
    first minute, before saving anything. Older cards get fp16 instead,
    which a T4 runs natively.
    """
    if device != "cuda" or capability_major is None:
        return False, False
    if capability_major >= 8:
        return False, True
    return True, False


def load_pairs(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("query") and r.get("positive"):
                rows.append(r)
    return rows


def build_dataset(pairs, use_hard_negatives=True):
    """Build the training table.

    BGE expects its instruction prefix on queries only, and the index was
    built the same way (see sebi_config.format_query), so training must
    match or the fine-tuned model will be mismatched with its own index.
    """
    from datasets import Dataset
    from sebi_config import format_query

    have_negs = sum(1 for p in pairs if p.get("negatives"))
    use_triplets = use_hard_negatives and have_negs >= len(pairs) * 0.5

    if use_triplets:
        data = {"anchor": [], "positive": [], "negative": []}
        for p in pairs:
            negs = p.get("negatives") or []
            if not negs:
                continue
            data["anchor"].append(format_query(p["query"]))
            data["positive"].append(p["positive"])
            data["negative"].append(negs[0])
        safe_print(f"  triplets with mined hard negatives: {len(data['anchor']):,}")
    else:
        data = {"anchor": [], "positive": []}
        for p in pairs:
            data["anchor"].append(format_query(p["query"]))
            data["positive"].append(p["positive"])
        safe_print(f"  pairs (in-batch negatives only): {len(data['anchor']):,}")
        if use_hard_negatives:
            safe_print("  (too few mined negatives to train on triplets)")

    return Dataset.from_dict(data)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune the SEBI retriever.")
    ap.add_argument("--pairs", default=PAIRS_FILE)
    ap.add_argument("--output", default=OUTPUT_DIR)
    ap.add_argument("--base-model", default=EMBED_MODEL)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32,
                    help="Larger is better for this loss: every other item in "
                         "the batch acts as a negative. Lower it if the GPU "
                         "runs out of memory.")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--val-fraction", type=float, default=0.05,
                    help="Held back to watch for overfitting during training.")
    ap.add_argument("--no-hard-negatives", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        import torch
        from sentence_transformers import (
            SentenceTransformer, SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )
        # The loss classes moved in newer sentence-transformers releases;
        # the old path still works but warns, and will eventually go.
        try:
            from sentence_transformers.sentence_transformer.losses import (
                MultipleNegativesRankingLoss,
            )
        except ImportError:
            from sentence_transformers.losses import MultipleNegativesRankingLoss
    except ImportError as e:
        safe_print(f"Missing dependency: {e}")
        safe_print('Run:  pip install "sentence-transformers>=3.0" accelerate datasets')
        return

    if not os.path.exists(args.pairs):
        safe_print(f"No training data at {args.pairs}.")
        safe_print("Run sebi_generate_training_data.py first.")
        return

    pairs = load_pairs(args.pairs)
    safe_print(f"{len(pairs):,} training pairs loaded")
    if len(pairs) < 200:
        safe_print("\nThat is very few pairs. Fine-tuning on this much data")
        safe_print("usually moves the metric by noise rather than learning.")
        safe_print("Generate at least a couple of thousand first.")
        return

    random.seed(args.seed)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_fraction))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    safe_print(f"  train {len(train_pairs):,}   ·   validation {n_val:,}")

    train_ds = build_dataset(train_pairs, not args.no_hard_negatives)
    val_ds = build_dataset(val_pairs, not args.no_hard_negatives)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    safe_print(f"\nBase model : {args.base_model}")
    safe_print(f"Device     : {device}")
    if device == "cpu":
        safe_print("  (CPU training will be slow; expect hours rather than "
                   "minutes)")

    model = SentenceTransformer(args.base_model, device=device)
    loss = MultipleNegativesRankingLoss(model)

    # Transformers v5 deprecated warmup_ratio in favour of a float
    # warmup_steps; v4 still needs warmup_ratio. Passing the wrong one
    # either warns forever or, once removed, crashes, so pick by version.
    import transformers
    if int(transformers.__version__.split(".")[0]) >= 5:
        warmup_kwargs = {"warmup_steps": args.warmup_ratio}
    else:
        warmup_kwargs = {"warmup_ratio": args.warmup_ratio}

    capability = (torch.cuda.get_device_capability()[0]
                  if device == "cuda" else None)
    use_fp16, use_bf16 = precision_flags(device, capability)
    safe_print(f"Precision  : {'bf16' if use_bf16 else 'fp16' if use_fp16 else 'fp32'}")

    train_args = SentenceTransformerTrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        **warmup_kwargs,
        # bf16 where the GPU supports it, fp16 otherwise; both roughly
        # halve memory use and let a larger batch fit, which this loss
        # benefits from directly.
        fp16=use_fp16,
        bf16=use_bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        report_to=[],
        seed=args.seed,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        loss=loss,
    )

    safe_print(f"\nTraining for {args.epochs} epoch(s), batch {args.batch_size} ...\n")
    trainer.train()

    final = os.path.join(args.output, "final")
    model.save_pretrained(final)
    safe_print(f"\nSaved to {final}")

    safe_print("\nNext steps:")
    safe_print(f"  1. In sebi_config.py set:  EMBED_MODEL = \"{final}\"")
    safe_print("  2. Rebuild the index:      python sebi_build_index.py --reset")
    safe_print("     (required — vectors from a different model are not")
    safe_print("      comparable, and mixing them fails silently)")
    safe_print("  3. Re-measure:             python sebi_eval_retrieval.py --verbose")
    safe_print("\nCompare against the pre-training baseline. If recall@5 has")
    safe_print("not moved, say so — a null result honestly reported is worth")
    safe_print("more than a tuned number.")


if __name__ == "__main__":
    main()
