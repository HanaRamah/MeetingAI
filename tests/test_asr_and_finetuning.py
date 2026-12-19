"""Unit tests for Whisper ASR timestamp conversion, chunk-boundary deduplication,
Bonus Multilingual Auto-Language mode, and offline Whisper fine-tuning components
(AMIWhisperDataset, DataCollatorSpeechSeq2SeqWithPadding -100 loss masking,
test-leakage guard, and validation WER metric callback).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile as scipy_wavfile

from src.asr_whisper import (
    LocalTranscriptionSpan,
    TranscribedSegment,
    WhisperTranscriber,
    convert_local_to_meeting_timestamps,
    deduplicate_chunk_boundaries,
    parse_whisper_timestamped_text,
)
from src.audio_processing import SpeechChunk, load_audio_mono_16k
from src.config import ASRConfig, FineTuningConfig
from src.dataset_prep import PreparedClipRecord
from src.fine_tuning import (
    AMIWhisperDataset,
    DataCollatorSpeechSeq2SeqWithPadding,
    build_compute_metrics_fn,
    find_latest_intermediate_checkpoint,
    has_completed_checkpoint,
    run_whisper_finetuning,
    verify_no_test_leakage,
)


def test_whisper_timestamp_parsing_and_global_offset() -> None:
    raw_decoded = (
        "<|startoftranscript|><|en|><|transcribe|>"
        "<|0.00|> Let us discuss the remote.<|2.40|>"
        "<|2.40|> Sounds like a great plan.<|5.10|><|endoftext|>"
    )
    spans = parse_whisper_timestamped_text(raw_decoded, chunk_duration=6.0, language_code="en")
    assert len(spans) == 2
    assert spans[0].text == "Let us discuss the remote."
    assert spans[0].local_start == 0.0
    assert spans[0].local_end == 2.4
    assert spans[1].local_start == 2.4
    assert spans[1].local_end == 5.1

    chunk = SpeechChunk(chunk_index=3, start_time=40.0, end_time=46.0)
    global_segs = convert_local_to_meeting_timestamps(chunk, spans)
    assert len(global_segs) == 2
    assert global_segs[0].start_time == 40.0
    assert global_segs[0].end_time == 42.4
    assert global_segs[1].start_time == 42.4
    assert global_segs[1].end_time == 45.1


def test_chunk_boundary_text_deduplication() -> None:
    segs = [
        TranscribedSegment(
            start_time=0.0,
            end_time=29.8,
            text="We need to finalize the remote control",
            chunk_index=0,
        ),
        TranscribedSegment(
            start_time=29.5,
            end_time=45.0,
            text="the remote control button layout today.",
            chunk_index=1,
        ),
        TranscribedSegment(
            start_time=52.0,
            end_time=58.0,
            text="Today we also check marketing budget.",
            chunk_index=2,
        ),
    ]
    deduped = deduplicate_chunk_boundaries(segs, max_boundary_gap_sec=1.2, max_ngram=10)
    assert len(deduped) == 3
    assert deduped[0].text == "We need to finalize the remote control"
    assert deduped[1].text == "button layout today."
    # Distant chunk (>1.2s gap) keeps "Today" intact
    assert deduped[2].text == "Today we also check marketing budget."


def test_bonus_multilingual_auto_language_dummy_transcriber(
    synthetic_two_speaker_wav: Path,
) -> None:
    audio, sr = load_audio_mono_16k(synthetic_two_speaker_wav)
    chunks = [
        SpeechChunk(chunk_index=0, start_time=0.5, end_time=4.5),
        SpeechChunk(chunk_index=1, start_time=6.0, end_time=10.5),
        SpeechChunk(chunk_index=2, start_time=6.0, end_time=10.5),
    ]
    transcriber = WhisperTranscriber(
        config=ASRConfig(model_mode="dummy_multilingual")
    )
    segs = transcriber.transcribe_chunks(audio, chunks, sr=sr)
    assert len(segs) >= 2
    assert all(s.language_code is not None and s.language_name is not None for s in segs)
    detected_names = {s.language_name for s in segs}
    assert "English" in detected_names
    assert "French" in detected_names


def test_finetuning_leakage_guard_and_data_collator_masking(
    tmp_path: Path,
    dummy_whisper_processor: SimpleNamespace,
) -> None:
    # Create two tiny 16 kHz synthetic WAV clips
    sr = 16000
    c1 = tmp_path / "c1.wav"
    c2 = tmp_path / "c2.wav"
    scipy_wavfile.write(str(c1), sr, np.zeros(sr * 2, dtype=np.int16))
    scipy_wavfile.write(str(c2), sr, np.zeros(sr * 3, dtype=np.int16))

    train_recs = [
        PreparedClipRecord(
            clip_id="ES2002a_A_0000",
            meeting_id="ES2002a",
            session_id="ES2002",
            split="train",
            speaker="A",
            start_time=1.0,
            end_time=3.0,
            duration=2.0,
            text="hello meeting world",
            audio_path=str(c1),
        ),
        PreparedClipRecord(
            clip_id="ES2002a_B_0001",
            meeting_id="ES2002a",
            session_id="ES2002",
            split="train",
            speaker="B",
            start_time=4.0,
            end_time=7.0,
            duration=3.0,
            text="short clip",
            audio_path=str(c2),
        ),
    ]
    val_recs = [
        PreparedClipRecord(
            clip_id="ES2003a_A_0000",
            meeting_id="ES2003a",
            session_id="ES2003",
            split="validation",
            speaker="A",
            start_time=0.0,
            end_time=2.0,
            duration=2.0,
            text="validation utterance",
            audio_path=str(c1),
        )
    ]

    # Clean train/val passes leakage check
    verify_no_test_leakage(train_recs, val_recs)

    # Injecting a held-out test meeting (ES2004a or ES2014b) MUST raise ValueError
    leaked_rec = PreparedClipRecord(
        clip_id="ES2004a_A_0000",
        meeting_id="ES2004a",
        session_id="ES2004",
        split="test",
        speaker="A",
        start_time=0.0,
        end_time=2.0,
        duration=2.0,
        text="forbidden test audio",
        audio_path=str(c1),
    )
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_no_test_leakage(train_recs + [leaked_rec], val_recs)

    # Verify AMIWhisperDataset & DataCollatorSpeechSeq2SeqWithPadding
    ds = AMIWhisperDataset(train_recs, processor=dummy_whisper_processor)
    assert len(ds) == 2

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=dummy_whisper_processor,
        decoder_start_token_id=dummy_whisper_processor.tokenizer.bos_token_id,
    )
    batch = collator([ds[0], ds[1]])

    assert batch["input_features"].shape == (2, 80, 3000)
    labels = batch["labels"]
    assert labels.shape[0] == 2
    # Leading BOS token must have been stripped
    assert not (labels[:, 0] == dummy_whisper_processor.tokenizer.bos_token_id).any()
    # Second sequence ("short clip", 2 words + EOS) is shorter than first (3 words + EOS),
    # so its padded trailing token MUST be masked with -100!
    assert int(labels[1, -1].item()) == -100

    # Verify compute_metrics callback handles -100 label masking cleanly
    compute_metrics = build_compute_metrics_fn(dummy_whisper_processor)
    pred_tensor = labels.clone()
    pred_tensor[pred_tensor == -100] = dummy_whisper_processor.tokenizer.pad_token_id
    metrics = compute_metrics(
        SimpleNamespace(
            predictions=pred_tensor.numpy(),
            label_ids=labels.numpy(),
        )
    )
    assert metrics["wer"] == 0.0


def test_checkpoint_resume_detection_and_completed_reuse(tmp_path: Path) -> None:
    import json

    drive_ckpt_dir = tmp_path / "drive_checkpoints" / "whisper-small-en-ami-best"
    drive_ckpt_dir.mkdir(parents=True)

    assert find_latest_intermediate_checkpoint(drive_ckpt_dir) is None
    assert not has_completed_checkpoint(drive_ckpt_dir)

    # Create intermediate checkpoints (plus an incomplete one lacking trainer_state.json)
    (drive_ckpt_dir / "checkpoint-150").mkdir()
    (drive_ckpt_dir / "checkpoint-150" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (drive_ckpt_dir / "checkpoint-300").mkdir()
    (drive_ckpt_dir / "checkpoint-300" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (drive_ckpt_dir / "checkpoint-450").mkdir()  # incomplete write before disconnect

    latest = find_latest_intermediate_checkpoint(drive_ckpt_dir)
    assert latest == str(drive_ckpt_dir / "checkpoint-300")

    # Mark final checkpoint completed on Drive and verify run_whisper_finetuning reuses it
    # immediately without touching network or retraining!
    (drive_ckpt_dir / "adapter_model.safetensors").write_bytes(b"DUMMY_WEIGHTS")
    (drive_ckpt_dir / "training_summary.json").write_text(
        json.dumps({"best_validation_wer_pct": 18.4, "saved_model_dir": str(drive_ckpt_dir)}),
        encoding="utf-8",
    )
    assert has_completed_checkpoint(drive_ckpt_dir)

    rec = PreparedClipRecord(
        clip_id="ES2002a_A_0000",
        meeting_id="ES2002a",
        session_id="ES2002",
        split="train",
        speaker="A",
        start_time=0.0,
        end_time=2.0,
        duration=2.0,
        text="hello",
        audio_path=str(tmp_path / "dummy.wav"),
    )
    val_rec = PreparedClipRecord(
        clip_id="ES2003a_A_0000",
        meeting_id="ES2003a",
        session_id="ES2003",
        split="validation",
        speaker="A",
        start_time=0.0,
        end_time=2.0,
        duration=2.0,
        text="hello val",
        audio_path=str(tmp_path / "dummy.wav"),
    )

    reused_summary = run_whisper_finetuning(
        train_records=[rec],
        val_records=[val_rec],
        config=FineTuningConfig(output_dir=str(drive_ckpt_dir), reuse_completed=True),
    )
    assert reused_summary["reused_existing_checkpoint"] is True
    assert reused_summary["best_validation_wer_pct"] == 18.4

