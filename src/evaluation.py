"""Evaluation utilities for MeetingAI:
  1. Consistent English text normalization and Word Error Rate (WER) calculation.
  2. Fair held-out comparison of Baseline vs. Fine-tuned Whisper (identical VAD
     segmentation, decoding, and normalization; zero reference input at test time)
     measuring both WER and processing time / Real-Time Factor (RTF).
  3. Speaker turn evaluation using reference timestamps and Hungarian-algorithm
     label-matched agreement (arbitrary speaker IDs), with explicit reporting of
     overlapping speech regions.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.alignment import OVERLAPPING_SPEECH_LIMITATION
from src.asr_whisper import TranscribedSegment, WhisperTranscriber

try:
    import jiwer as _jiwer  # type: ignore

    HAS_JIWER = hasattr(_jiwer, "process_words")
except ImportError:
    _jiwer = None
    HAS_JIWER = False
from src.audio_processing import (
    SpeechChunk,
    detect_speech_vad,
    load_audio_mono_16k,
)
from src.config import TARGET_SAMPLE_RATE, VADConfig
from src.dataset_prep import AMISegment
from src.diarization import SpeakerTurn

# Common English contractions standardized prior to punctuation stripping
_CONTRACTIONS: Tuple[Tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, flags=re.IGNORECASE), repl)
    for pat, repl in [
        (r"\bwon't\b", "will not"),
        (r"\bcan't\b", "cannot"),
        (r"\bshan't\b", "shall not"),
        (r"\blet's\b", "let us"),
        (r"\bi'm\b", "i am"),
        (r"\bit's\b", "it is"),
        (r"\bthat's\b", "that is"),
        (r"\bthere's\b", "there is"),
        (r"\bwhat's\b", "what is"),
        (r"\bwho's\b", "who is"),
        (r"\bhere's\b", "here is"),
        (r"\bhe's\b", "he is"),
        (r"\bshe's\b", "she is"),
        (r"n't\b", " not"),
        (r"'re\b", " are"),
        (r"'ve\b", " have"),
        (r"'ll\b", " will"),
        (r"'d\b", " would"),
    ]
)

_BRACKET_NOISE_RE = re.compile(r"(\[[^\]]*\]|\([^)]*\)|<[^>]*>)")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text_for_wer(text: str) -> str:
    """Apply identical text normalization to reference and predicted transcripts."""
    if not text:
        return ""
    s = text.lower().replace("’", "'").replace("`", "'")
    s = _BRACKET_NOISE_RE.sub(" ", s)
    for pattern, repl in _CONTRACTIONS:
        s = pattern.sub(repl, s)
    # Remove remaining apostrophes/hyphens/punctuation
    s = s.replace("'", "")
    s = _NON_WORD_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


@dataclass
class WERResult:
    """Detailed Word Error Rate breakdown."""

    wer: float
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int
    hyp_words: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_wer_details(reference: str, hypothesis: str, normalize: bool = True) -> WERResult:
    """Compute exact word-level Levenshtein WER = (S + D + I) / N."""
    ref_str = normalize_text_for_wer(reference) if normalize else reference.strip()
    hyp_str = normalize_text_for_wer(hypothesis) if normalize else hypothesis.strip()

    ref_tokens = ref_str.split() if ref_str else []
    hyp_tokens = hyp_str.split() if hyp_str else []

    n = len(ref_tokens)
    m = len(hyp_tokens)

    if n == 0:
        return WERResult(
            wer=0.0 if m == 0 else 1.0,
            substitutions=0,
            deletions=0,
            insertions=m,
            ref_words=0,
            hyp_words=m,
        )

    if HAS_JIWER:
        out = _jiwer.process_words(ref_str, hyp_str)
        subs = int(out.substitutions)
        dels = int(out.deletions)
        ins = int(out.insertions)
        return WERResult(
            wer=round((subs + dels + ins) / float(n), 6),
            substitutions=subs,
            deletions=dels,
            insertions=ins,
            ref_words=n,
            hyp_words=m,
        )

    # Fallback pure-Python DP table storing (cost, subs, dels, ins) in two rows
    prev_cost = list(range(m + 1))
    prev_s = [0] * (m + 1)
    prev_d = [0] * (m + 1)
    prev_i = list(range(m + 1))

    for i in range(1, n + 1):
        curr_cost = [0] * (m + 1)
        curr_s = [0] * (m + 1)
        curr_d = [0] * (m + 1)
        curr_i = [0] * (m + 1)

        curr_cost[0] = i
        curr_d[0] = i

        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp_tokens[j - 1]:
                curr_cost[j] = prev_cost[j - 1]
                curr_s[j] = prev_s[j - 1]
                curr_d[j] = prev_d[j - 1]
                curr_i[j] = prev_i[j - 1]
            else:
                sub_c = prev_cost[j - 1] + 1
                del_c = prev_cost[j] + 1
                ins_c = curr_cost[j - 1] + 1
                best = min(sub_c, del_c, ins_c)
                curr_cost[j] = best
                if best == sub_c:
                    curr_s[j] = prev_s[j - 1] + 1
                    curr_d[j] = prev_d[j - 1]
                    curr_i[j] = prev_i[j - 1]
                elif best == del_c:
                    curr_s[j] = prev_s[j]
                    curr_d[j] = prev_d[j] + 1
                    curr_i[j] = prev_i[j]
                else:
                    curr_s[j] = curr_s[j - 1]
                    curr_d[j] = curr_d[j - 1]
                    curr_i[j] = curr_i[j - 1] + 1

        prev_cost, prev_s, prev_d, prev_i = curr_cost, curr_s, curr_d, curr_i

    subs, dels, ins = prev_s[m], prev_d[m], prev_i[m]
    wer_val = (subs + dels + ins) / float(n)
    return WERResult(
        wer=round(wer_val, 6),
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_words=n,
        hyp_words=m,
    )


def compute_corpus_wer(
    references: Sequence[str],
    hypotheses: Sequence[str],
    normalize: bool = True,
) -> WERResult:
    """Compute micro-averaged corpus WER across multiple recordings/utterances."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses."
        )

    tot_s = tot_d = tot_i = tot_ref = tot_hyp = 0
    for ref, hyp in zip(references, hypotheses):
        res = compute_wer_details(ref, hyp, normalize=normalize)
        tot_s += res.substitutions
        tot_d += res.deletions
        tot_i += res.insertions
        tot_ref += res.ref_words
        tot_hyp += res.hyp_words

    wer_val = (tot_s + tot_d + tot_i) / float(tot_ref) if tot_ref > 0 else 0.0
    return WERResult(
        wer=round(wer_val, 6),
        substitutions=tot_s,
        deletions=tot_d,
        insertions=tot_i,
        ref_words=tot_ref,
        hyp_words=tot_hyp,
    )


# ---------------------------------------------------------------------------
# Held-Out ASR Comparison (Baseline vs Fine-Tuned Whisper)
# ---------------------------------------------------------------------------


def build_meeting_reference_text(reference_segments: Sequence[Dict[str, object]]) -> str:
    """Assemble chronological meeting-level reference transcript from AMI XML segments."""
    ordered = sorted(
        reference_segments,
        key=lambda s: (float(s["start_time"]), float(s["end_time"])),  # type: ignore[arg-type]
    )
    texts = [
        str(s["text"]).strip()
        for s in ordered
        if str(s.get("text", "")).strip()
    ]
    return " ".join(texts)


def evaluate_asr_on_heldout_meetings(
    meeting_ids: Sequence[str],
    audio_dir: Path,
    reference_segments_by_meeting: Dict[str, List[Dict[str, object]]],
    baseline_transcriber: WhisperTranscriber,
    finetuned_transcriber: WhisperTranscriber,
    vad_config: Optional[VADConfig] = None,
    finetuned_segments_out: Optional[Dict[str, List[TranscribedSegment]]] = None,
) -> Dict[str, object]:
    """Compare Baseline and Fine-Tuned Whisper on held-out test audio.

    Guarantees (Section 5):
      - Identical VAD speech segmentation (computed once per meeting WAV).
      - Zero reference annotations used as model input at test time.
      - Identical decoding settings and text normalization.
      - Reports per-meeting and aggregate WER, processing time, and RTF.
    """
    cfg = vad_config or VADConfig()

    base_s = base_d = base_i = base_ref_w = base_hyp_w = 0
    ft_s = ft_d = ft_i = ft_ref_w = ft_hyp_w = 0

    base_total_sec = 0.0
    ft_total_sec = 0.0
    total_audio_sec = 0.0
    per_meeting_reports: List[Dict[str, object]] = []

    for idx, meeting_id in enumerate(meeting_ids, start=1):
        wav_path = audio_dir / f"{meeting_id}.Mix-Headset.wav"
        audio, sr = load_audio_mono_16k(wav_path, target_sr=TARGET_SAMPLE_RATE, normalize=True)
        audio_dur = audio.size / float(sr)
        total_audio_sec += audio_dur

        # Identical blind test-time VAD segmentation
        vad_chunks: List[SpeechChunk] = detect_speech_vad(audio, config=cfg)
        ref_text = build_meeting_reference_text(
            reference_segments_by_meeting.get(meeting_id, [])
        )

        print(
            f"  [{idx}/{len(meeting_ids)}] {meeting_id} ({audio_dur / 60:.1f} min, "
            f"{len(vad_chunks)} VAD chunks) ...",
            flush=True,
        )

        t0 = time.perf_counter()
        base_segs = baseline_transcriber.transcribe_chunks(audio, vad_chunks, sr=sr)
        base_elapsed = time.perf_counter() - t0
        base_hyp = " ".join(s.text for s in base_segs)

        t1 = time.perf_counter()
        ft_segs = finetuned_transcriber.transcribe_chunks(audio, vad_chunks, sr=sr)
        ft_elapsed = time.perf_counter() - t1
        ft_hyp = " ".join(s.text for s in ft_segs)

        if finetuned_segments_out is not None:
            finetuned_segments_out[meeting_id] = ft_segs

        base_total_sec += base_elapsed
        ft_total_sec += ft_elapsed

        base_wer = compute_wer_details(ref_text, base_hyp, normalize=True)
        ft_wer = compute_wer_details(ref_text, ft_hyp, normalize=True)

        base_s += base_wer.substitutions
        base_d += base_wer.deletions
        base_i += base_wer.insertions
        base_ref_w += base_wer.ref_words
        base_hyp_w += base_wer.hyp_words

        ft_s += ft_wer.substitutions
        ft_d += ft_wer.deletions
        ft_i += ft_wer.insertions
        ft_ref_w += ft_wer.ref_words
        ft_hyp_w += ft_wer.hyp_words

        print(
            f"    baseline WER={base_wer.wer * 100:.2f}% ({base_elapsed:.1f}s) | "
            f"finetuned WER={ft_wer.wer * 100:.2f}% ({ft_elapsed:.1f}s)",
            flush=True,
        )

        per_meeting_reports.append(
            {
                "meeting_id": meeting_id,
                "audio_duration_sec": round(audio_dur, 2),
                "num_vad_chunks": len(vad_chunks),
                "baseline_wer": base_wer.wer,
                "finetuned_wer": ft_wer.wer,
                "baseline_time_sec": round(base_elapsed, 3),
                "finetuned_time_sec": round(ft_elapsed, 3),
            }
        )

    agg_base = WERResult(
        wer=round((base_s + base_d + base_i) / float(base_ref_w), 6) if base_ref_w > 0 else 0.0,
        substitutions=base_s,
        deletions=base_d,
        insertions=base_i,
        ref_words=base_ref_w,
        hyp_words=base_hyp_w,
    )
    agg_ft = WERResult(
        wer=round((ft_s + ft_d + ft_i) / float(ft_ref_w), 6) if ft_ref_w > 0 else 0.0,
        substitutions=ft_s,
        deletions=ft_d,
        insertions=ft_i,
        ref_words=ft_ref_w,
        hyp_words=ft_hyp_w,
    )

    rel_improvement_pct = (
        ((agg_base.wer - agg_ft.wer) / agg_base.wer * 100.0)
        if agg_base.wer > 0
        else 0.0
    )

    return {
        "evaluated_meetings": list(meeting_ids),
        "total_audio_duration_sec": round(total_audio_sec, 2),
        "baseline": {
            **agg_base.to_dict(),
            "processing_time_sec": round(base_total_sec, 3),
            "rtf": round(base_total_sec / max(total_audio_sec, 1e-6), 4),
        },
        "finetuned": {
            **agg_ft.to_dict(),
            "processing_time_sec": round(ft_total_sec, 3),
            "rtf": round(ft_total_sec / max(total_audio_sec, 1e-6), 4),
        },
        "absolute_wer_reduction": round(agg_base.wer - agg_ft.wer, 6),
        "relative_wer_improvement_pct": round(rel_improvement_pct, 2),
        "per_meeting": per_meeting_reports,
    }


# ---------------------------------------------------------------------------
# Speaker Diarization Evaluation (Label-Matched Agreement via Hungarian Match)
# ---------------------------------------------------------------------------


@dataclass
class SpeakerEvalResult:
    """Speaker turn evaluation metrics using label-matched agreement."""

    label_matched_accuracy_non_overlap: float
    label_matched_accuracy_all_speech: float
    diarization_error_rate_non_overlap: float
    missed_speech_rate: float
    false_alarm_rate: float
    speaker_confusion_rate: float
    overlap_speech_ratio: float
    evaluated_duration_sec: float
    optimal_pred_to_ref_mapping: Dict[str, str]
    overlap_handling_note: str = OVERLAPPING_SPEECH_LIMITATION

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_speaker_turns(
    reference_turns: Sequence[Tuple[float, float, str]],
    predicted_turns: Sequence[SpeakerTurn],
    total_duration_sec: Optional[float] = None,
    frame_step_sec: float = 0.02,
) -> SpeakerEvalResult:
    """Evaluate predicted speaker turns against reference timestamps using
    optimal 1-to-1 permutation matching (Hungarian algorithm).

    Because unsupervised K-means cluster labels ('Speaker 1'..'Speaker K') are
    arbitrary relative to AMI reference IDs ('A'..'D'), we build the frame-level
    co-occurrence matrix between reference and predicted speakers and solve
    linear_sum_assignment to find the optimal label bijection.

    Overlapping Speech Handling:
      - Frames with >= 2 simultaneous reference speakers are tracked explicitly
        and reported via `overlap_speech_ratio`.
      - Agreement is reported BOTH on single-speaker regions (`_non_overlap`,
        standard for hard single-label diarization without source separation)
        AND across all active speech frames (`_all_speech`, where matching any
        currently active reference speaker via the optimal mapping counts as
        correct).
    """
    max_ref_t = max((end for _, end, _ in reference_turns), default=0.0)
    max_pred_t = max((t.end_time for t in predicted_turns), default=0.0)
    dur = (
        float(total_duration_sec)
        if total_duration_sec is not None
        else max(max_ref_t, max_pred_t)
    )

    if dur <= 0.0 or not reference_turns:
        return SpeakerEvalResult(
            label_matched_accuracy_non_overlap=0.0,
            label_matched_accuracy_all_speech=0.0,
            diarization_error_rate_non_overlap=0.0,
            missed_speech_rate=0.0,
            false_alarm_rate=0.0,
            speaker_confusion_rate=0.0,
            overlap_speech_ratio=0.0,
            evaluated_duration_sec=round(dur, 2),
            optimal_pred_to_ref_mapping={},
        )

    num_frames = max(1, int(np.ceil(dur / frame_step_sec)))
    ref_speakers = sorted({spk for _, _, spk in reference_turns})
    pred_speakers = sorted({t.speaker for t in predicted_turns})

    ref_to_idx = {s: i for i, s in enumerate(ref_speakers)}
    pred_to_idx = {s: i for i, s in enumerate(pred_speakers)}

    ref_active = np.zeros((num_frames, len(ref_speakers)), dtype=bool)
    for start, end, spk in reference_turns:
        if end <= start:
            continue
        f0 = max(0, int(np.floor(start / frame_step_sec)))
        f1 = min(num_frames, int(np.ceil(end / frame_step_sec)))
        if f1 > f0:
            ref_active[f0:f1, ref_to_idx[spk]] = True

    pred_active = np.full(num_frames, -1, dtype=np.int32)
    for turn in predicted_turns:
        if turn.end_time <= turn.start_time:
            continue
        f0 = max(0, int(np.floor(turn.start_time / frame_step_sec)))
        f1 = min(num_frames, int(np.ceil(turn.end_time / frame_step_sec)))
        if f1 > f0:
            pred_active[f0:f1] = pred_to_idx[turn.speaker]

    ref_count_per_frame = np.sum(ref_active, axis=1)
    any_ref_speech = ref_count_per_frame >= 1
    single_ref_mask = ref_count_per_frame == 1
    overlap_ref_mask = ref_count_per_frame >= 2

    total_speech_frames = int(np.sum(any_ref_speech))
    single_speech_frames = int(np.sum(single_ref_mask))
    overlap_speech_frames = int(np.sum(overlap_ref_mask))
    overlap_ratio = (
        overlap_speech_frames / float(total_speech_frames)
        if total_speech_frames > 0
        else 0.0
    )

    # Build contingency matrix C[ref_i, pred_j] on single-speaker frames
    # (plus 0.5 weight on overlap frames so ties break sensibly)
    contingency = np.zeros((len(ref_speakers), len(pred_speakers)), dtype=np.float64)
    if pred_speakers:
        valid_pred_mask = pred_active >= 0
        for r_idx in range(len(ref_speakers)):
            r_single = single_ref_mask & ref_active[:, r_idx] & valid_pred_mask
            r_ov = overlap_ref_mask & ref_active[:, r_idx] & valid_pred_mask
            for p_idx in range(len(pred_speakers)):
                p_mask = pred_active == p_idx
                contingency[r_idx, p_idx] = float(
                    np.sum(r_single & p_mask) + 0.5 * np.sum(r_ov & p_mask)
                )

    pred_to_ref_idx: Dict[int, int] = {}
    pred_to_ref_name: Dict[str, str] = {}
    if pred_speakers and ref_speakers:
        row_ind, col_ind = linear_sum_assignment(-contingency)
        for r_i, p_j in zip(row_ind, col_ind):
            if contingency[r_i, p_j] > 0:
                pred_to_ref_idx[int(p_j)] = int(r_i)
                pred_to_ref_name[pred_speakers[int(p_j)]] = ref_speakers[int(r_i)]

    # Compute single-speaker (non-overlap) agreement & DER components
    matched_single = 0
    missed_single = 0
    confusion_single = 0

    if single_speech_frames > 0:
        single_indices = np.where(single_ref_mask)[0]
        true_r_for_single = np.argmax(ref_active[single_indices], axis=1)
        pred_for_single = pred_active[single_indices]

        for r_true, p_pred in zip(true_r_for_single, pred_for_single):
            if p_pred < 0:
                missed_single += 1
            elif pred_to_ref_idx.get(int(p_pred), -999) == int(r_true):
                matched_single += 1
            else:
                confusion_single += 1

    false_alarm_frames = int(np.sum((~any_ref_speech) & (pred_active >= 0)))

    acc_non_overlap = (
        matched_single / float(single_speech_frames)
        if single_speech_frames > 0
        else 0.0
    )
    missed_rate = (
        missed_single / float(single_speech_frames)
        if single_speech_frames > 0
        else 0.0
    )
    fa_rate = (
        false_alarm_frames / float(max(single_speech_frames, 1))
        if single_speech_frames > 0
        else 0.0
    )
    conf_rate = (
        confusion_single / float(single_speech_frames)
        if single_speech_frames > 0
        else 0.0
    )
    der_non_overlap = missed_rate + fa_rate + conf_rate

    # Compute all-speech agreement (including overlap regions)
    matched_all = 0
    if total_speech_frames > 0:
        speech_indices = np.where(any_ref_speech)[0]
        for f_idx in speech_indices:
            p_pred = int(pred_active[f_idx])
            mapped_r = pred_to_ref_idx.get(p_pred, -1)
            if mapped_r >= 0 and ref_active[f_idx, mapped_r]:
                matched_all += 1

    acc_all = (
        matched_all / float(total_speech_frames) if total_speech_frames > 0 else 0.0
    )

    return SpeakerEvalResult(
        label_matched_accuracy_non_overlap=round(acc_non_overlap, 4),
        label_matched_accuracy_all_speech=round(acc_all, 4),
        diarization_error_rate_non_overlap=round(der_non_overlap, 4),
        missed_speech_rate=round(missed_rate, 4),
        false_alarm_rate=round(fa_rate, 4),
        speaker_confusion_rate=round(conf_rate, 4),
        overlap_speech_ratio=round(overlap_ratio, 4),
        evaluated_duration_sec=round(dur, 2),
        optimal_pred_to_ref_mapping=pred_to_ref_name,
    )
