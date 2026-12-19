"""Transcript alignment by timestamp overlap, chronological ordering,
keyword search, and TXT/JSON export.

Simultaneous / Overlapping Speech Limitation
--------------------------------------------
MeetingAI processes single-channel mixed audio (e.g., AMI *.Mix-Headset.wav)
without blind source separation. When two or more participants talk at the same
time:
  1. Acoustic Superposition: Overlapping voices mix additively in the waveform
     and log-Mel spectrogram, so Whisper typically transcribes the louder
     dominant voice (or interleaves words from both speakers).
  2. Blended Speaker Embeddings: A 1-2s ECAPA-TDNN window spanning simultaneous
     speech produces a blended embedding vector between the active speakers,
     and hard K-means clustering assigns each window to a single centroid.
  3. Dominant-Overlap Assignment: Each transcribed span is matched to the single
     speaker turn with greatest temporal overlap.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from src.asr_whisper import TranscribedSegment
from src.diarization import SpeakerTurn

OVERLAPPING_SPEECH_LIMITATION = (
    "Simultaneous speech separation is not performed: mixed single-channel audio "
    "superimposes overlapping voices in both log-Mel features and 1-2s ECAPA-TDNN "
    "windows. Hard K-means clustering assigns one cluster per window, and timestamp-"
    "overlap alignment attributes each recognized text span to the single dominant "
    "overlapping speaker turn."
)


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.xx (or HH:MM:SS.xx if >= 1 hour)."""
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec - (hours * 3600 + minutes * 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{rem:05.2f}"
    return f"{minutes:02d}:{rem:05.2f}"


@dataclass
class TranscriptEntry:
    """A single chronological, speaker-attributed meeting transcript entry."""

    start_time: float
    end_time: float
    speaker: str
    text: str
    language_code: Optional[str] = None
    language_name: Optional[str] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def timestamp_label(self) -> str:
        return f"{format_timestamp(self.start_time)} - {format_timestamp(self.end_time)}"

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["timestamp"] = self.timestamp_label
        return data


def compute_interval_overlap(
    start_a: float, end_a: float, start_b: float, end_b: float
) -> float:
    """Compute intersection duration (seconds) between [start_a, end_a] and [start_b, end_b]."""
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _interval_distance(
    start_a: float, end_a: float, start_b: float, end_b: float
) -> float:
    """Temporal distance between two disjoint intervals (0.0 if overlapping)."""
    if end_a < start_b:
        return start_b - end_a
    if end_b < start_a:
        return start_a - end_b
    return 0.0


def align_transcript_with_speakers(
    transcribed_segments: Sequence[TranscribedSegment],
    speaker_turns: Sequence[SpeakerTurn],
    merge_adjacent_same_speaker: bool = True,
    merge_gap_sec: float = 0.50,
    default_speaker: str = "Speaker 1",
) -> List[TranscriptEntry]:
    """Align recognized Whisper text segments with diarized speaker turns by
    maximum timestamp overlap while strictly preserving chronological order.
    """
    if not transcribed_segments:
        return []

    ordered_segs = sorted(
        transcribed_segments, key=lambda s: (s.start_time, s.end_time)
    )

    aligned: List[TranscriptEntry] = []
    for seg in ordered_segs:
        txt = seg.text.strip()
        if not txt:
            continue

        if not speaker_turns:
            assigned_speaker = default_speaker
        else:
            overlap_by_speaker: Dict[str, float] = {}
            for turn in speaker_turns:
                ov = compute_interval_overlap(
                    seg.start_time, seg.end_time, turn.start_time, turn.end_time
                )
                if ov > 0.0:
                    overlap_by_speaker[turn.speaker] = (
                        overlap_by_speaker.get(turn.speaker, 0.0) + ov
                    )

            if overlap_by_speaker:
                assigned_speaker = max(
                    overlap_by_speaker.items(), key=lambda kv: kv[1]
                )[0]
            else:
                # Fallback when boundary rounding leaves 0s overlap: nearest turn
                nearest_turn = min(
                    speaker_turns,
                    key=lambda t: _interval_distance(
                        seg.start_time, seg.end_time, t.start_time, t.end_time
                    ),
                )
                assigned_speaker = nearest_turn.speaker

        aligned.append(
            TranscriptEntry(
                start_time=round(seg.start_time, 3),
                end_time=round(seg.end_time, 3),
                speaker=assigned_speaker,
                text=txt,
                language_code=seg.language_code,
                language_name=seg.language_name,
            )
        )

    # Guarantee strict chronological order
    aligned.sort(key=lambda e: (e.start_time, e.end_time))

    if not merge_adjacent_same_speaker or len(aligned) <= 1:
        return aligned

    merged: List[TranscriptEntry] = [aligned[0]]
    for entry in aligned[1:]:
        prev = merged[-1]
        same_lang = (entry.language_code or "en") == (prev.language_code or "en")
        if (
            entry.speaker == prev.speaker
            and same_lang
            and (entry.start_time - prev.end_time) <= merge_gap_sec
        ):
            merged[-1] = TranscriptEntry(
                start_time=prev.start_time,
                end_time=max(prev.end_time, entry.end_time),
                speaker=prev.speaker,
                text=f"{prev.text} {entry.text}".strip(),
                language_code=prev.language_code,
                language_name=prev.language_name,
            )
        else:
            merged.append(entry)

    return merged


def search_transcript(
    entries: Sequence[TranscriptEntry],
    query: str = "",
    speaker_filter: Optional[Sequence[str]] = None,
) -> List[TranscriptEntry]:
    """Filter transcript entries by case-insensitive keyword search and speaker filter."""
    q = query.strip().lower()
    allowed_speakers = set(speaker_filter) if speaker_filter else None

    results: List[TranscriptEntry] = []
    for entry in entries:
        if allowed_speakers is not None and entry.speaker not in allowed_speakers:
            continue
        if q:
            haystack = (
                f"{entry.speaker} {entry.language_name or ''} "
                f"{entry.timestamp_label} {entry.text}"
            ).lower()
            if q not in haystack:
                continue
        results.append(entry)
    return results


def export_transcript_txt(
    entries: Sequence[TranscriptEntry],
    include_language: bool = False,
) -> str:
    """Export speaker-attributed transcript as clean plain text (.txt)."""
    if not entries:
        return "No speech detected in recording.\n"

    lines: List[str] = []
    for entry in entries:
        if include_language and entry.language_name:
            lines.append(
                f"[{entry.timestamp_label}] [{entry.language_name}] {entry.speaker}: {entry.text}"
            )
        else:
            lines.append(f"[{entry.timestamp_label}] {entry.speaker}: {entry.text}")
    return "\n".join(lines) + "\n"


def export_transcript_json(
    entries: Sequence[TranscriptEntry],
    metadata: Optional[Dict[str, object]] = None,
) -> str:
    """Export speaker-attributed transcript and metadata as formatted JSON (.json)."""
    payload: Dict[str, object] = {
        "metadata": metadata or {},
        "num_entries": len(entries),
        "limitation_note": OVERLAPPING_SPEECH_LIMITATION,
        "transcript": [e.to_dict() for e in entries],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
