"""End-to-end MeetingAI pipeline orchestrator connecting audio preprocessing,
energy-based VAD, Whisper ASR (baseline / fine-tuned / bonus multilingual),
frozen ECAPA-TDNN + K-means speaker diarization, and timestamp-overlap alignment.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Union

import numpy as np

from src.alignment import (
    OVERLAPPING_SPEECH_LIMITATION,
    TranscriptEntry,
    align_transcript_with_speakers,
    export_transcript_json,
    export_transcript_txt,
)
from src.asr_whisper import TranscribedSegment, WhisperTranscriber
from src.audio_processing import (
    SpeechChunk,
    detect_speech_vad,
    load_audio_mono_16k,
)
from src.config import (
    ASRConfig,
    DiarizationConfig,
    TARGET_SAMPLE_RATE,
    VADConfig,
)
from src.diarization import SpeakerDiarizer, SpeakerTurn


@dataclass
class MeetingPipelineResult:
    """Complete result returned by MeetingAIPipeline.process_audio()."""

    audio: np.ndarray
    sample_rate: int
    duration_sec: float
    vad_chunks: List[SpeechChunk]
    speaker_turns: List[SpeakerTurn]
    transcribed_segments: List[TranscribedSegment]
    transcript: List[TranscriptEntry]
    processing_time_sec: float
    model_mode: str
    num_speakers_requested: int
    is_empty_speech: bool = False
    detected_languages: List[str] = field(default_factory=list)

    @property
    def is_multilingual(self) -> bool:
        return self.model_mode in ("multilingual", "dummy_multilingual")

    def to_txt(self) -> str:
        return export_transcript_txt(
            self.transcript, include_language=self.is_multilingual
        )

    def to_json(self, extra_metadata: Optional[Dict[str, object]] = None) -> str:
        meta: Dict[str, object] = {
            "sample_rate": self.sample_rate,
            "duration_sec": round(self.duration_sec, 3),
            "processing_time_sec": round(self.processing_time_sec, 3),
            "model_mode": self.model_mode,
            "num_speakers_requested": self.num_speakers_requested,
            "num_vad_chunks": len(self.vad_chunks),
            "num_speaker_turns": len(self.speaker_turns),
            "is_empty_speech": self.is_empty_speech,
        }
        if self.detected_languages:
            meta["detected_languages"] = self.detected_languages
        if extra_metadata:
            meta.update(extra_metadata)
        return export_transcript_json(self.transcript, metadata=meta)


class MeetingAIPipeline:
    """Integrated MeetingAI system pipeline (Section 4 diagram)."""

    def __init__(
        self,
        vad_config: Optional[VADConfig] = None,
        asr_config: Optional[ASRConfig] = None,
        diarization_config: Optional[DiarizationConfig] = None,
        transcriber: Optional[WhisperTranscriber] = None,
        diarizer: Optional[SpeakerDiarizer] = None,
    ) -> None:
        self.vad_config = vad_config or VADConfig()
        self.asr_config = asr_config or ASRConfig()
        self.diarization_config = diarization_config or DiarizationConfig()

        use_dummy_diarizer = self.asr_config.model_mode in (
            "dummy",
            "dummy_multilingual",
        )
        self.transcriber = transcriber or WhisperTranscriber(config=self.asr_config)
        self.diarizer = diarizer or SpeakerDiarizer(
            config=self.diarization_config,
            use_dummy=use_dummy_diarizer,
        )

    def process_audio(
        self,
        source: Union[str, Path, bytes, BinaryIO],
        filename_hint: Optional[str] = None,
        num_speakers: Optional[int] = None,
    ) -> MeetingPipelineResult:
        """Run full MeetingAI pipeline on a WAV or MP3 recording."""
        k_speakers = (
            int(num_speakers)
            if num_speakers is not None
            else self.diarization_config.num_speakers
        )
        if not (2 <= k_speakers <= 4):
            raise ValueError(
                f"Number of speakers must be between 2 and 4 (got {k_speakers})."
            )

        t0 = time.perf_counter()

        # 1. Mono, 16 kHz, peak amplitude normalization
        audio, sr = load_audio_mono_16k(
            source,
            filename_hint=filename_hint,
            target_sr=TARGET_SAMPLE_RATE,
            normalize=True,
        )
        duration_sec = audio.size / float(sr)

        # 2. Energy-based VAD (merge nearby intervals & split >30s chunks)
        vad_chunks = detect_speech_vad(audio, config=self.vad_config)

        # Handle silent / empty-speech recordings gracefully (Section 6)
        if not vad_chunks:
            elapsed = time.perf_counter() - t0
            return MeetingPipelineResult(
                audio=audio,
                sample_rate=sr,
                duration_sec=duration_sec,
                vad_chunks=[],
                speaker_turns=[],
                transcribed_segments=[],
                transcript=[],
                processing_time_sec=elapsed,
                model_mode=self.asr_config.model_mode,
                num_speakers_requested=k_speakers,
                is_empty_speech=True,
                detected_languages=[],
            )

        # 3. Whisper ASR transcription + timestamp offset + boundary deduplication
        transcribed_segments = self.transcriber.transcribe_chunks(
            audio, vad_chunks, sr=sr
        )

        # 4. Frozen ECAPA-TDNN window embeddings + L2 norm + K-means + turn merging
        speaker_turns = self.diarizer.diarize(
            audio, vad_chunks, sr=sr, num_speakers=k_speakers
        )

        # 5. Align recognized text and speaker turns by timestamp overlap
        transcript = align_transcript_with_speakers(
            transcribed_segments=transcribed_segments,
            speaker_turns=speaker_turns,
            merge_adjacent_same_speaker=True,
        )

        langs = sorted(
            {
                e.language_name
                for e in transcript
                if e.language_name is not None and e.language_name != ""
            }
        )
        is_empty = len(transcript) == 0
        elapsed = time.perf_counter() - t0

        return MeetingPipelineResult(
            audio=audio,
            sample_rate=sr,
            duration_sec=duration_sec,
            vad_chunks=vad_chunks,
            speaker_turns=speaker_turns,
            transcribed_segments=transcribed_segments,
            transcript=transcript,
            processing_time_sec=elapsed,
            model_mode=self.asr_config.model_mode,
            num_speakers_requested=k_speakers,
            is_empty_speech=is_empty,
            detected_languages=langs,
        )
