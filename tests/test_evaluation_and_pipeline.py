"""Unit tests for text normalization, WER calculation, Hungarian label-matched
speaker evaluation (with overlapping speech tracking), held-out ASR comparison,
and the end-to-end MeetingAIPipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from scipy.io import wavfile as scipy_wavfile

from src.asr_whisper import LocalTranscriptionSpan, WhisperTranscriber
from src.audio_processing import AudioLoadError
from src.config import ASRConfig, DiarizationConfig, VADConfig
from src.diarization import SpeakerTurn
from src.evaluation import (
    compute_corpus_wer,
    compute_wer_details,
    evaluate_asr_on_heldout_meetings,
    evaluate_speaker_turns,
    normalize_text_for_wer,
)
from src.pipeline import MeetingAIPipeline


class _FixedPhraseBackend:
    """Mock ASR backend returning a fixed phrase per chunk for WER evaluation tests."""

    def __init__(self, phrases: Sequence[str]) -> None:
        self._phrases = list(phrases)
        self._idx = 0

    def transcribe_chunk_audio(
        self, chunk_audio: np.ndarray, sr: int = 16000
    ) -> list[LocalTranscriptionSpan]:
        dur = len(chunk_audio) / float(sr)
        txt = self._phrases[self._idx % len(self._phrases)]
        self._idx += 1
        return [LocalTranscriptionSpan(local_start=0.0, local_end=dur, text=txt)]


def test_text_normalization_and_wer_calculation() -> None:
    norm = normalize_text_for_wer("Let's review! Don't wait... [laughter] It's great.")
    assert norm == "let us review do not wait it is great"

    exact = compute_wer_details("Let's start the meeting.", "let us start the meeting")
    assert exact.wer == 0.0

    # Reference: 4 words ("we need four buttons"), Hypothesis: "we want four" (1 sub + 1 del = 2/4 = 0.5)
    partial = compute_wer_details("we need four buttons", "we want four")
    assert partial.substitutions == 1
    assert partial.deletions == 1
    assert partial.insertions == 0
    assert partial.wer == 0.5

    corpus = compute_corpus_wer(
        ["hello world", "one two three"],
        ["hello world", "one four three"],
    )
    # 1 substitution across 5 total reference words = 0.2
    assert corpus.wer == 0.2


def test_hungarian_label_matched_speaker_evaluation_with_overlap() -> None:
    # Reference uses AMI labels 'A' and 'B', with a 1-second overlap on [4.0..5.0]
    ref_turns = [
        (0.0, 5.0, "A"),
        (4.0, 9.0, "B"),
    ]
    # Predicted uses permuted anonymous labels ('Speaker 2' corresponds to 'A', 'Speaker 1' to 'B')
    pred_turns = [
        SpeakerTurn(start_time=0.0, end_time=4.5, speaker="Speaker 2"),
        SpeakerTurn(start_time=4.5, end_time=9.0, speaker="Speaker 1"),
    ]

    res = evaluate_speaker_turns(ref_turns, pred_turns, total_duration_sec=9.0)
    assert res.optimal_pred_to_ref_mapping == {"Speaker 2": "A", "Speaker 1": "B"}
    # Single-speaker regions ([0..4] -> A, [5..9] -> B) match 100% under optimal permutation!
    assert res.label_matched_accuracy_non_overlap >= 0.99
    # All-speech regions ([0..9], including [4..5] overlap where either A or B is active) also match!
    assert res.label_matched_accuracy_all_speech >= 0.99
    # 1.0s overlap out of 9.0s active speech -> ~0.1111
    assert 0.10 <= res.overlap_speech_ratio <= 0.13


def test_heldout_baseline_vs_finetuned_comparison(
    synthetic_two_speaker_wav: Path,
    tmp_path: Path,
) -> None:
    # Copy synthetic WAV as a fake held-out meeting ES2004a.Mix-Headset.wav
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True)
    target_wav = audio_dir / "ES2004a.Mix-Headset.wav"
    target_wav.write_bytes(synthetic_two_speaker_wav.read_bytes())

    refs = {
        "ES2004a": [
            {"start_time": 0.5, "end_time": 4.5, "speaker": "A", "text": "hello design team"},
            {"start_time": 6.0, "end_time": 10.5, "speaker": "B", "text": "review remote budget"},
        ]
    }

    baseline_tx = WhisperTranscriber(
        config=ASRConfig(model_mode="dummy"),
        backend=_FixedPhraseBackend(["hello wrong word", "review other cost"]),
    )
    finetuned_tx = WhisperTranscriber(
        config=ASRConfig(model_mode="dummy"),
        backend=_FixedPhraseBackend(["hello design team", "review remote budget"]),
    )

    report = evaluate_asr_on_heldout_meetings(
        meeting_ids=["ES2004a"],
        audio_dir=audio_dir,
        reference_segments_by_meeting=refs,
        baseline_transcriber=baseline_tx,
        finetuned_transcriber=finetuned_tx,
    )

    assert report["finetuned"]["wer"] == 0.0  # type: ignore[index]
    assert report["baseline"]["wer"] > report["finetuned"]["wer"]  # type: ignore[index]
    assert report["relative_wer_improvement_pct"] == 100.0


def test_end_to_end_pipeline_modes_and_error_handling(
    synthetic_two_speaker_wav: Path,
    tmp_path: Path,
) -> None:
    # 1. Normal 2-speaker dummy pipeline run
    pipeline = MeetingAIPipeline(
        vad_config=VADConfig(energy_threshold=0.025),
        asr_config=ASRConfig(model_mode="dummy"),
        diarization_config=DiarizationConfig(num_speakers=2),
    )
    result = pipeline.process_audio(synthetic_two_speaker_wav, num_speakers=2)
    assert not result.is_empty_speech
    assert len(result.vad_chunks) == 2
    assert len(result.transcript) == 2
    assert {e.speaker for e in result.transcript} == {"Speaker 1", "Speaker 2"}

    txt_out = result.to_txt()
    json_out = json.loads(result.to_json())
    assert "Speaker 1:" in txt_out
    assert "Speaker 2:" in txt_out
    assert json_out["num_entries"] == 2

    # 2. Bonus Multilingual dummy pipeline run
    multi_pipeline = MeetingAIPipeline(
        asr_config=ASRConfig(model_mode="dummy_multilingual"),
        diarization_config=DiarizationConfig(num_speakers=2),
    )
    multi_res = multi_pipeline.process_audio(synthetic_two_speaker_wav, num_speakers=2)
    assert multi_res.is_multilingual
    assert len(multi_res.detected_languages) >= 1
    assert "[English]" in multi_res.to_txt()

    # 3. Empty speech (silent recording) graceful handling
    silent_wav = tmp_path / "silent.wav"
    scipy_wavfile.write(str(silent_wav), 16000, np.zeros(16000 * 3, dtype=np.int16))
    silent_res = pipeline.process_audio(silent_wav, num_speakers=2)
    assert silent_res.is_empty_speech
    assert silent_res.transcript == []
    assert "No speech detected" in silent_res.to_txt()

    # 4. Invalid audio file raises AudioLoadError cleanly
    corrupt_file = tmp_path / "bad.mp3"
    corrupt_file.write_bytes(b"")
    with pytest.raises(AudioLoadError):
        pipeline.process_audio(corrupt_file, num_speakers=2)


def test_streamlit_gui_headless_smoke() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest  # type: ignore

    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception
    # Ensure NO manual language selection dropdown exists in the GUI (Section 8 Bonus rule)
    all_labels = [w.label for w in at.selectbox] + [w.label for w in at.radio]
    assert not any("select language" in lbl.lower() or "target language" in lbl.lower() for lbl in all_labels)

