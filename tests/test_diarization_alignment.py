"""Unit tests for frozen ECAPA-TDNN windowing, L2 normalization, K-means
clustering (2-4 speakers), turn merging, timestamp-overlap alignment, search,
and TXT/JSON transcript export.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.alignment import (
    align_transcript_with_speakers,
    export_transcript_json,
    export_transcript_txt,
    search_transcript,
)
from src.asr_whisper import TranscribedSegment
from src.audio_processing import SpeechChunk, detect_speech_vad, load_audio_mono_16k
from src.config import DiarizationConfig
from src.diarization import (
    SpeakerDiarizer,
    SpeakerTurn,
    build_speech_windows,
    cluster_speaker_embeddings,
    l2_normalize_embeddings,
)


def test_embedding_l2_normalization_and_speaker_count_bounds() -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(10, 192)).astype(np.float32) * 5.0
    normed = l2_normalize_embeddings(raw)
    norms = np.linalg.norm(normed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    for invalid_k in (1, 5, 0):
        with pytest.raises(ValueError, match="between 2 and 4"):
            cluster_speaker_embeddings(normed, num_speakers=invalid_k)

    for valid_k in (2, 3, 4):
        labels = cluster_speaker_embeddings(normed, num_speakers=valid_k)
        assert labels.shape == (10,)
        assert len(set(labels.tolist())) <= valid_k


def test_windowing_clustering_and_turn_merging(
    synthetic_two_speaker_wav: Path,
) -> None:
    audio, sr = load_audio_mono_16k(synthetic_two_speaker_wav)
    vad_chunks = detect_speech_vad(audio)
    assert len(vad_chunks) == 2

    windows = build_speech_windows(vad_chunks, window_sec=1.5, hop_sec=0.75)
    assert len(windows) >= 6
    assert all(0.25 <= w.duration <= 1.501 for w in windows)

    diarizer = SpeakerDiarizer(
        config=DiarizationConfig(num_speakers=2, window_sec=1.5, hop_sec=0.75),
        use_dummy=True,
    )
    turns = diarizer.diarize(audio, vad_chunks, sr=sr, num_speakers=2)

    # First speech region (220 Hz) -> Speaker 1, Second region (1400 Hz) -> Speaker 2
    assert len(turns) == 2
    assert turns[0].speaker == "Speaker 1"
    assert turns[1].speaker == "Speaker 2"
    assert turns[0].end_time < turns[1].start_time


def test_timestamp_overlap_alignment_search_and_export() -> None:
    turns = [
        SpeakerTurn(start_time=0.0, end_time=5.0, speaker="Speaker 1"),
        SpeakerTurn(start_time=5.2, end_time=11.0, speaker="Speaker 2"),
    ]
    # Intentionally unsorted input to verify chronological sorting
    segments = [
        TranscribedSegment(
            start_time=5.5,
            end_time=8.0,
            text="I agree on the battery specification.",
            chunk_index=1,
            language_code="en",
            language_name="English",
        ),
        TranscribedSegment(
            start_time=0.4,
            end_time=4.2,
            text="Let us start with industrial design.",
            chunk_index=0,
            language_code="en",
            language_name="English",
        ),
        # Majority overlap (2.0s with Speaker 2 vs 0.2s with Speaker 1) -> Speaker 2
        TranscribedSegment(
            start_time=4.8,
            end_time=7.2,
            text="Good point.",
            chunk_index=1,
            language_code="en",
            language_name="English",
        ),
    ]

    aligned = align_transcript_with_speakers(
        transcribed_segments=segments,
        speaker_turns=turns,
        merge_adjacent_same_speaker=False,
    )
    assert len(aligned) == 3
    # Chronological order preserved
    assert aligned[0].start_time < aligned[1].start_time < aligned[2].start_time
    assert aligned[0].speaker == "Speaker 1"
    assert aligned[1].speaker == "Speaker 2"
    assert aligned[2].speaker == "Speaker 2"

    # Search filtering
    matches = search_transcript(aligned, query="battery")
    assert len(matches) == 1
    assert "battery" in matches[0].text.lower()

    spk1_only = search_transcript(aligned, query="", speaker_filter=["Speaker 1"])
    assert len(spk1_only) == 1
    assert spk1_only[0].speaker == "Speaker 1"

    # TXT export (standard & multilingual)
    txt_std = export_transcript_txt(aligned, include_language=False)
    assert "Speaker 1: Let us start with industrial design." in txt_std

    txt_multi = export_transcript_txt(aligned, include_language=True)
    assert "[English] Speaker 1:" in txt_multi

    # JSON export
    json_str = export_transcript_json(aligned, metadata={"meeting": "demo"})
    parsed = json.loads(json_str)
    assert parsed["num_entries"] == 3
    assert parsed["metadata"]["meeting"] == "demo"
    assert len(parsed["transcript"]) == 3
