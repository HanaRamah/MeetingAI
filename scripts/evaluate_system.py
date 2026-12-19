#!/usr/bin/env python3
"""Evaluate MeetingAI on held-out AMI test meetings (ES2004a..d, ES2014a..d):
  1. Baseline vs. Fine-tuned Whisper WER and processing time / RTF using identical
     blind energy-based VAD segmentation, decoding, and text normalization.
  2. Speaker turn evaluation using reference timestamps and Hungarian-algorithm
     label-matched agreement (reporting single-speaker agreement, all-speech
     agreement, DER breakdown, and overlap speech ratio).
  3. Export example speaker-attributed transcripts (TXT and JSON) for submission.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import (
    align_transcript_with_speakers,
    export_transcript_json,
    export_transcript_txt,
)
from src.asr_whisper import TranscribedSegment, WhisperTranscriber
from src.audio_processing import detect_speech_vad, load_audio_mono_16k
from src.config import (
    ANNOTATIONS_DIR,
    ASRConfig,
    AUDIO_DIR,
    BASELINE_WHISPER_MODEL,
    DEFAULT_FINETUNED_DIR,
    DiarizationConfig,
    MANIFESTS_DIR,
    OUTPUTS_DIR,
    TARGET_SAMPLE_RATE,
    TEST_MEETINGS,
    VADConfig,
)
from src.dataset_prep import discover_meeting_speakers, parse_meeting_annotations
from src.diarization import SpeakerDiarizer
from src.evaluation import evaluate_asr_on_heldout_meetings, evaluate_speaker_turns


def _load_or_parse_test_references(
    meeting_ids: List[str],
    manifests_dir: Path,
    annotations_dir: Path,
) -> Dict[str, List[Dict[str, object]]]:
    ref_json = manifests_dir / "reference_segments_test.json"
    if ref_json.exists():
        loaded = json.loads(ref_json.read_text(encoding="utf-8"))
        if all(m in loaded for m in meeting_ids):
            return loaded

    refs: Dict[str, List[Dict[str, object]]] = {}
    for m_id in meeting_ids:
        segs = parse_meeting_annotations(m_id, annotations_dir)
        refs[m_id] = [
            {
                "segment_id": s.segment_id,
                "meeting_id": s.meeting_id,
                "speaker": s.speaker,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "text": s.text,
                "is_overlapping": s.is_overlapping,
                "has_valid_text": s.has_valid_text,
            }
            for s in segs
        ]
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline vs Fine-Tuned Whisper WER and ECAPA-TDNN Speaker Diarization."
    )
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--annotations-dir", type=Path, default=ANNOTATIONS_DIR)
    parser.add_argument("--manifests-dir", type=Path, default=MANIFESTS_DIR)
    parser.add_argument(
        "--finetuned-model",
        type=str,
        default=str(DEFAULT_FINETUNED_DIR),
        help="Path or Hub ID of fine-tuned Whisper checkpoint.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument(
        "--meetings",
        nargs="*",
        default=None,
        help="Optional subset of test meeting IDs (default: all 8 test meetings ES2004a..d, ES2014a..d).",
    )
    parser.add_argument("--energy-threshold", type=float, default=0.025)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run full evaluation even if full_evaluation_report.json already exists on Drive/disk.",
    )
    args = parser.parse_args()

    report_path = args.output_dir / "full_evaluation_report.json"
    if not args.force and report_path.exists():
        cached = json.loads(report_path.read_text(encoding="utf-8"))
        print(f"[Reused] Loaded existing evaluation report from '{report_path}':")
        print(
            f"  Baseline Test WER  : {cached['asr_evaluation']['baseline']['wer'] * 100:.2f}%"
        )
        print(
            f"  Fine-Tuned Test WER: {cached['asr_evaluation']['finetuned']['wer'] * 100:.2f}%"
        )
        print(
            f"  Speaker Agreement  : {cached['speaker_evaluation']['mean_label_matched_accuracy_non_overlap'] * 100:.2f}%"
        )
        return

    target_meetings = args.meetings if args.meetings else list(TEST_MEETINGS)
    present_meetings = [
        m
        for m in target_meetings
        if (args.audio_dir / f"{m}.Mix-Headset.wav").exists()
    ]
    if not present_meetings:
        raise FileNotFoundError(
            f"None of the requested test WAV files were found in {args.audio_dir}."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir = args.output_dir / "example_transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    vad_cfg = VADConfig(energy_threshold=args.energy_threshold)
    refs_by_meeting = _load_or_parse_test_references(
        present_meetings, args.manifests_dir, args.annotations_dir
    )

    print("Loading Baseline Whisper and Fine-Tuned Whisper models...")
    baseline_transcriber = WhisperTranscriber(
        config=ASRConfig(
            model_mode="baseline",
            baseline_model_id=BASELINE_WHISPER_MODEL,
            num_beams=args.num_beams,
        )
    )
    finetuned_transcriber = WhisperTranscriber(
        config=ASRConfig(
            model_mode="finetuned",
            finetuned_model_path=args.finetuned_model,
            num_beams=args.num_beams,
        )
    )

    print(f"Evaluating ASR WER and processing speed on {len(present_meetings)} test meeting(s)...", flush=True)
    ft_segments_by_meeting: Dict[str, List[TranscribedSegment]] = {}
    asr_report = evaluate_asr_on_heldout_meetings(
        meeting_ids=present_meetings,
        audio_dir=args.audio_dir,
        reference_segments_by_meeting=refs_by_meeting,
        baseline_transcriber=baseline_transcriber,
        finetuned_transcriber=finetuned_transcriber,
        vad_config=vad_cfg,
        finetuned_segments_out=ft_segments_by_meeting,
    )

    print("Evaluating Frozen ECAPA-TDNN + K-means Speaker Diarization & exporting transcripts...")
    diarizer = SpeakerDiarizer(config=DiarizationConfig(num_speakers=4))
    speaker_per_meeting: List[Dict[str, object]] = []

    for m_id in present_meetings:
        wav_path = args.audio_dir / f"{m_id}.Mix-Headset.wav"
        audio, sr = load_audio_mono_16k(wav_path, target_sr=TARGET_SAMPLE_RATE, normalize=True)
        dur = audio.size / float(sr)
        vad_chunks = detect_speech_vad(audio, config=vad_cfg)

        ref_spk_list = discover_meeting_speakers(m_id, args.annotations_dir)
        k_spk = min(4, max(2, len(ref_spk_list) or 4))

        pred_turns = diarizer.diarize(audio, vad_chunks, sr=sr, num_speakers=k_spk)
        ref_tuples: List[Tuple[float, float, str]] = [
            (float(s["start_time"]), float(s["end_time"]), str(s["speaker"]))  # type: ignore[arg-type]
            for s in refs_by_meeting.get(m_id, [])
        ]
        spk_eval = evaluate_speaker_turns(
            reference_turns=ref_tuples,
            predicted_turns=pred_turns,
            total_duration_sec=dur,
        )
        speaker_per_meeting.append(
            {
                "meeting_id": m_id,
                "num_speakers": k_spk,
                **spk_eval.to_dict(),
            }
        )

        # Reuse fine-tuned transcripts computed above (avoid transcribing test audio twice)
        ft_segs = ft_segments_by_meeting.get(m_id)
        if ft_segs is None:
            ft_segs = finetuned_transcriber.transcribe_chunks(audio, vad_chunks, sr=sr)
        aligned_entries = align_transcript_with_speakers(ft_segs, pred_turns)
        (transcripts_dir / f"{m_id}_transcript.txt").write_text(
            export_transcript_txt(aligned_entries), encoding="utf-8"
        )
        (transcripts_dir / f"{m_id}_transcript.json").write_text(
            export_transcript_json(
                aligned_entries,
                metadata={"meeting_id": m_id, "model": args.finetuned_model},
            ),
            encoding="utf-8",
        )

    mean_acc_single = (
        sum(float(x["label_matched_accuracy_non_overlap"]) for x in speaker_per_meeting)  # type: ignore[arg-type]
        / len(speaker_per_meeting)
    )
    mean_acc_all = (
        sum(float(x["label_matched_accuracy_all_speech"]) for x in speaker_per_meeting)  # type: ignore[arg-type]
        / len(speaker_per_meeting)
    )
    mean_overlap_ratio = (
        sum(float(x["overlap_speech_ratio"]) for x in speaker_per_meeting)  # type: ignore[arg-type]
        / len(speaker_per_meeting)
    )

    full_report = {
        "asr_evaluation": asr_report,
        "speaker_evaluation": {
            "mean_label_matched_accuracy_non_overlap": round(mean_acc_single, 4),
            "mean_label_matched_accuracy_all_speech": round(mean_acc_all, 4),
            "mean_overlap_speech_ratio": round(mean_overlap_ratio, 4),
            "per_meeting": speaker_per_meeting,
        },
    }

    report_path = args.output_dir / "full_evaluation_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("\n================ EVALUATION COMPLETE ================")
    print(f"Baseline Test WER  : {asr_report['baseline']['wer'] * 100:.2f}% "  # type: ignore[index]
          f"(Time: {asr_report['baseline']['processing_time_sec']}s)")  # type: ignore[index]
    print(f"Fine-Tuned Test WER: {asr_report['finetuned']['wer'] * 100:.2f}% "  # type: ignore[index]
          f"(Time: {asr_report['finetuned']['processing_time_sec']}s)")  # type: ignore[index]
    print(f"Speaker Agreement (Non-Overlap): {mean_acc_single * 100:.2f}%")
    print(f"Speaker Agreement (All Speech) : {mean_acc_all * 100:.2f}%")
    print(f"Full report saved to: {report_path}")


if __name__ == "__main__":
    main()
