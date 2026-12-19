#!/usr/bin/env python3
"""Fine-tune openai/whisper-small.en on AMI training clips (1-3 epochs) using
either LoRA (PEFT) or full fine-tuning, saving the best checkpoint by validation WER.

Designed to run on Google Colab GPU (e.g., T4 / L4 / A100).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_WHISPER_MODEL,
    DEFAULT_FINETUNED_DIR,
    FineTuningConfig,
    MANIFESTS_DIR,
)
from src.dataset_prep import load_manifest_records
from src.fine_tuning import run_whisper_finetuning


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper (openai/whisper-small.en) on AMI Meeting Corpus."
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=MANIFESTS_DIR / "train_manifest.json",
        help="Path to train_manifest.json or train_manifest.csv.",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=MANIFESTS_DIR / "validation_manifest.json",
        help="Path to validation_manifest.json or validation_manifest.csv.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=BASELINE_WHISPER_MODEL,
        help="Pretrained Whisper checkpoint (default: openai/whisper-small.en).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FINETUNED_DIR,
        help="Directory to save best checkpoint and training_config.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["lora", "full"],
        default="lora",
        help="Fine-tuning mode: 'lora' (parameter-efficient, default) or 'full'.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (defaults to 1e-4 for LoRA, 1e-5 for full fine-tuning).",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore any existing completed checkpoint in output-dir and retrain from scratch.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume from intermediate checkpoint-* folders in output-dir.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    use_lora = args.mode == "lora"
    resolved_lr = args.lr if args.lr is not None else (1e-4 if use_lora else 1e-5)

    train_records = load_manifest_records(args.train_manifest)
    val_records = load_manifest_records(args.val_manifest)

    cfg = FineTuningConfig(
        base_model_id=args.base_model,
        output_dir=str(args.output_dir),
        use_lora=use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=resolved_lr,
        fp16=not args.no_fp16,
        auto_resume=not (args.no_resume or args.force_retrain),
        reuse_completed=not args.force_retrain,
        seed=args.seed,
    )

    print(
        f"Starting Whisper fine-tuning ({'LoRA' if use_lora else 'Full'}) on "
        f"{len(train_records)} train clips and {len(val_records)} validation clips..."
    )
    summary = run_whisper_finetuning(
        train_records=train_records,
        val_records=val_records,
        config=cfg,
    )
    print("\nFine-Tuning Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
