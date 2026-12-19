"""Whisper fine-tuning module on AMI Meeting Corpus (Full fine-tuning or LoRA).

Implements:
  - Strict train/validation/test isolation check (test meetings never touched).
  - Lazy PyTorch Dataset extracting 80-bin log-Mel features and tokenized labels
    via WhisperProcessor.
  - DataCollatorSpeechSeq2SeqWithPadding masking padded label tokens with -100.
  - Validation WER computation and best-checkpoint saving via Seq2SeqTrainer.
  - Full training settings & validation history persistence (training_config.json).
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.audio_processing import load_audio_mono_16k
from src.config import (
     FineTuningConfig,
    MAX_CLIP_DURATION_SEC,
    TARGET_SAMPLE_RATE,
    TEST_MEETINGS,
    TEST_SESSIONS,
)
from src.dataset_prep import PreparedClipRecord
from src.evaluation import compute_corpus_wer


def verify_no_test_leakage(
    train_records: Sequence[PreparedClipRecord],
    val_records: Sequence[PreparedClipRecord],
) -> None:
    """Assert that no held-out AMI test meetings/sessions appear in train or validation."""
    forbidden_meetings = set(TEST_MEETINGS)
    forbidden_sessions = set(TEST_SESSIONS)

    for split_label, records in (("train", train_records), ("validation", val_records)):
        for rec in records:
            if (
                rec.meeting_id in forbidden_meetings
                or rec.session_id in forbidden_sessions
                or rec.split == "test"
            ):
                raise ValueError(
                    f"Data leakage detected! Test recording '{rec.meeting_id}' "
                    f"found inside '{split_label}' split."
                )


class AMIWhisperDataset(Dataset):
    """Lazy-loading PyTorch Dataset pairing <=30s 16 kHz AMI audio clips with
    tokenized reference transcripts using WhisperProcessor.
    """

    def __init__(
        self,
        records: Sequence[PreparedClipRecord],
        processor: Any,
        max_label_length: int = 448,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        self.records: List[PreparedClipRecord] = [
            r
            for r in records
            if r.text.strip() and 0.0 < r.duration <= MAX_CLIP_DURATION_SEC + 1e-2
        ]
        self.processor = processor
        self.max_label_length = max_label_length
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        audio, sr = load_audio_mono_16k(
            rec.audio_path,
            target_sr=self.sample_rate,
            normalize=True,
        )
        # Truncate to 30.0s hard ceiling if sample rounding added 1-2 samples
        max_samples = int(MAX_CLIP_DURATION_SEC * sr)
        if audio.size > max_samples:
            audio = audio[:max_samples]

        input_features = self.processor.feature_extractor(
            audio,
            sampling_rate=sr,
        ).input_features[0]

        label_ids = self.processor.tokenizer(
            rec.text,
            truncation=True,
            max_length=self.max_label_length,
        ).input_ids

        return {
            "input_features": input_features,
            "labels": label_ids,
        }


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad log-Mel input_features and tokenized labels, masking padded label
    positions with -100 so they are ignored in sequence-to-sequence cross-entropy loss.
    """

    processor: Any
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], np.ndarray, torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Mask padding tokens with -100 for CrossEntropyLoss ignore_index
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # If tokenizer prepended BOS / decoder_start_token_id, strip it because
        # WhisperForConditionalGeneration prepends it internally when shifting labels
        if (
            labels.size(1) > 0
            and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item()
        ):
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def build_compute_metrics_fn(processor: Any) -> Callable[[Any], Dict[str, float]]:
    """Create a HuggingFace Seq2SeqTrainer compute_metrics callback reporting WER."""
    pad_token_id = processor.tokenizer.pad_token_id

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        pred_ids = eval_pred.predictions
        label_ids = eval_pred.label_ids

        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        pred_ids = np.asarray(pred_ids)
        label_ids = np.asarray(label_ids).copy()
        label_ids[label_ids == -100] = pad_token_id

        pred_strs = processor.tokenizer.batch_decode(
            pred_ids, skip_special_tokens=True
        )
        label_strs = processor.tokenizer.batch_decode(
            label_ids, skip_special_tokens=True
        )

        wer_res = compute_corpus_wer(label_strs, pred_strs, normalize=True)
        return {"wer": round(wer_res.wer * 100.0, 4)}

    return compute_metrics


_FINAL_WEIGHT_FILENAMES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.bin",
)


def has_completed_checkpoint(output_dir: Union[str, Path]) -> bool:
    """Return True if output_dir already contains a finished fine-tuned model/adapter."""
    out = Path(output_dir)
    if not out.is_dir() or not (out / "training_summary.json").exists():
        return False
    return any((out / fname).exists() for fname in _FINAL_WEIGHT_FILENAMES)


def find_latest_intermediate_checkpoint(output_dir: Union[str, Path]) -> str | None:
    """Locate the most recent valid HuggingFace `checkpoint-<step>` directory
    (e.g. saved on Google Drive before a Colab session disconnect).
    """
    out = Path(output_dir)
    if not out.is_dir():
        return None

    candidates: List[tuple[int, Path]] = []
    for child in out.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            suffix = child.name.split("checkpoint-", 1)[1]
            if suffix.isdigit() and (child / "trainer_state.json").exists():
                candidates.append((int(suffix), child))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return str(candidates[-1][1])


def run_whisper_finetuning(
    train_records: Sequence[PreparedClipRecord],
    val_records: Sequence[PreparedClipRecord],
    config: FineTuningConfig,
) -> Dict[str, Any]:
    """Fine-tune openai/whisper-small.en on AMI training clips (1-3 epochs),
    select and save the best checkpoint using validation WER, and record all settings.

    Checkpoint Persistence & Reuse:
      - If `config.reuse_completed` is True and `output_dir` already holds a
        completed checkpoint (`training_summary.json` + model/LoRA weights), it
        is reused immediately without retraining.
      - If `config.auto_resume` is True and intermediate `checkpoint-*` folders
        exist in `output_dir` (e.g. on Google Drive after a Colab timeout),
        training resumes automatically from the latest saved epoch/step.
    """
    verify_no_test_leakage(train_records, val_records)
    if not train_records:
        raise ValueError("Training clip list is empty. Run dataset preparation first.")
    if not val_records:
        raise ValueError("Validation clip list is empty. Run dataset preparation first.")

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reuse completed checkpoint if already saved on Drive / disk
    if config.reuse_completed and has_completed_checkpoint(out_dir):
        summary_path = out_dir / "training_summary.json"
        existing_summary: Dict[str, Any] = json.loads(
            summary_path.read_text(encoding="utf-8")
        )
        existing_summary["reused_existing_checkpoint"] = True
        print(
            f"[Checkpoint Reused] Found completed fine-tuned model at '{out_dir}'. "
            f"Skipping retraining (pass --force-retrain to train from scratch)."
        )
        return existing_summary

    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    set_seed(config.seed)

    processor = WhisperProcessor.from_pretrained(config.base_model_id)
    model = WhisperForConditionalGeneration.from_pretrained(config.base_model_id)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False

    if config.use_lora:
        from peft import LoraConfig, get_peft_model  # type: ignore

        # Note: omit task_type=SEQ_2_SEQ_LM so PeftModel preserves input_features
        # signature expected by WhisperForConditionalGeneration.
        lora_cfg = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=list(config.lora_target_modules),
            lora_dropout=config.lora_dropout,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    train_dataset = AMIWhisperDataset(
        train_records,
        processor=processor,
        max_label_length=config.max_label_length,
    )
    val_dataset = AMIWhisperDataset(
        val_records,
        processor=processor,
        max_label_length=config.max_label_length,
    )

    decoder_start_id = (
        model.config.decoder_start_token_id
        if hasattr(model, "config")
        else processor.tokenizer.bos_token_id
    )
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=int(decoder_start_id),
    )

    use_fp16 = bool(config.fp16 and torch.cuda.is_available())

    # Compatibility with both `eval_strategy` (Transformers >= 4.41)
    # and `evaluation_strategy` (older Transformers), and `warmup_steps`
    # accepting a float ratio in Transformers 5.x (where `warmup_ratio` was removed).
    sig_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_kwarg_name = (
        "eval_strategy" if "eval_strategy" in sig_params else "evaluation_strategy"
    )
    warmup_kwarg = (
        {"warmup_ratio": config.warmup_ratio}
        if "warmup_ratio" in sig_params
        else {"warmup_steps": config.warmup_ratio}
    )

    training_kwargs: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        **warmup_kwarg,
        "weight_decay": config.weight_decay,
        "num_train_epochs": config.num_train_epochs,
        "fp16": use_fp16,
        eval_kwarg_name: "epoch",
        "save_strategy": "epoch",
        "predict_with_generate": True,
        "generation_max_length": 225,
        "logging_steps": config.logging_steps,
        "load_best_model_at_end": True,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "save_total_limit": config.save_total_limit,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "report_to": ["none"],
        "seed": config.seed,
    }

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics_fn(processor),
        processing_class=processor.feature_extractor
        if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters
        else None,
        **(
            {"tokenizer": processor.feature_extractor}
            if "processing_class"
            not in inspect.signature(Seq2SeqTrainer.__init__).parameters
            else {}
        ),
    )

    # Check if an interrupted intermediate checkpoint-<step> exists on Drive / disk
    resume_ckpt = (
        find_latest_intermediate_checkpoint(out_dir) if config.auto_resume else None
    )

    # Measure & cache baseline (epoch 0) validation WER once so resumed runs reuse it
    baseline_cache_file = out_dir / "baseline_validation_metrics.json"
    if baseline_cache_file.exists() and resume_ckpt is not None:
        baseline_val_metrics = json.loads(
            baseline_cache_file.read_text(encoding="utf-8")
        )
    else:
        baseline_val_metrics = trainer.evaluate()
        baseline_cache_file.write_text(
            json.dumps(baseline_val_metrics, indent=2), encoding="utf-8"
        )

    if resume_ckpt is not None:
        print(f"[Checkpoint Resumed] Continuing training from '{resume_ckpt}'...")

    # Run fine-tuning (saving epoch checkpoints directly to out_dir / Google Drive)
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    # Evaluate best loaded checkpoint on validation set
    best_val_metrics = trainer.evaluate()

    # Save best model weights / LoRA adapter + processor
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))

    summary: Dict[str, Any] = {
        "training_config": config.to_dict(),
        "num_train_clips": len(train_dataset),
        "num_val_clips": len(val_dataset),
        "baseline_validation_wer_pct": baseline_val_metrics.get("eval_wer"),
        "best_validation_wer_pct": best_val_metrics.get("eval_wer"),
        "train_runtime_sec": train_result.metrics.get("train_runtime"),
        "train_loss": train_result.metrics.get("train_loss"),
        "resumed_from_checkpoint": resume_ckpt,
        "reused_existing_checkpoint": False,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "saved_model_dir": str(out_dir),
    }

    (out_dir / "training_config.json").write_text(
        json.dumps(config.to_dict(), indent=2), encoding="utf-8"
    )
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
