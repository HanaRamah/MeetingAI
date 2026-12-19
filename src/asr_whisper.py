"""Whisper ASR engine supporting:
  1. Baseline pretrained model (openai/whisper-small.en)
  2. Fine-tuned AMI model (Full checkpoint or LoRA PEFT adapter)
  3. Bonus Multilingual Auto-Language model (openai/whisper-small, zero manual language selection)
  4. Offline Dummy backend for unit tests & instant GUI testing without model downloads

Includes local-to-meeting timestamp conversion and chunk-boundary text deduplication.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from src.audio_processing import SpeechChunk
from src.config import (
    ASRConfig,
    BASELINE_WHISPER_MODEL,
    MULTILINGUAL_WHISPER_MODEL,
    TARGET_SAMPLE_RATE,
)

# Human-readable language names for Whisper ISO codes (Section 8 Bonus)
LANGUAGE_CODE_TO_NAME: Dict[str, str] = {
    "en": "English",
    "ar": "Arabic",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "tr": "Turkish",
    "hi": "Hindi",
    "pl": "Polish",
    "sv": "Swedish",
    "uk": "Ukrainian",
    "el": "Greek",
    "cs": "Czech",
    "ro": "Romanian",
    "da": "Danish",
    "fi": "Finnish",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "th": "Thai",
    "he": "Hebrew",
    "fa": "Persian",
    "ur": "Urdu",
}


def get_language_display_name(code: Optional[str]) -> Optional[str]:
    """Convert a Whisper language token/code (e.g. 'en' or '<|en|>') to display name."""
    if not code:
        return None
    cleaned = code.strip().replace("<|", "").replace("|>", "").lower()
    if not cleaned:
        return None
    return LANGUAGE_CODE_TO_NAME.get(cleaned, cleaned.upper())


@dataclass
class LocalTranscriptionSpan:
    """A recognized text span with timestamps local to a single speech chunk."""

    local_start: float
    local_end: float
    text: str
    language_code: Optional[str] = None
    language_name: Optional[str] = None


@dataclass
class TranscribedSegment:
    """A recognized text segment mapped onto the global meeting timeline."""

    start_time: float
    end_time: float
    text: str
    chunk_index: int = 0
    language_code: Optional[str] = None
    language_name: Optional[str] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


class ASRBackend(Protocol):
    """Protocol implemented by HuggingFace Whisper and offline dummy ASR backends."""

    def transcribe_chunk_audio(
        self,
        chunk_audio: np.ndarray,
        sr: int = TARGET_SAMPLE_RATE,
    ) -> List[LocalTranscriptionSpan]:
        ...


class DummyASRBackend:
    """Deterministic offline ASR backend for tests and zero-download demos."""

    def __init__(self, multilingual: bool = False) -> None:
        self.multilingual = multilingual
        self._phrases = [
            ("en", "Welcome everyone let us review the remote control prototype design."),
            ("en", "We should focus on button layout battery life and production cost."),
            ("fr", "Bonjour nous devons verifier les specifications techniques aujourd'hui."),
            ("ar", "مرحبا جميعا دعونا نناقش خطة المشروع والجدول الزمني"),
        ]
        self._call_count = 0

    def transcribe_chunk_audio(
        self,
        chunk_audio: np.ndarray,
        sr: int = TARGET_SAMPLE_RATE,
    ) -> List[LocalTranscriptionSpan]:
        dur = len(chunk_audio) / float(sr) if sr > 0 else 0.0
        if dur <= 0.05 or float(np.max(np.abs(chunk_audio))) < 1e-6:
            return []

        idx = self._call_count
        self._call_count += 1

        if self.multilingual:
            lang_code, phrase = self._phrases[idx % len(self._phrases)]
            return [
                LocalTranscriptionSpan(
                    local_start=0.0,
                    local_end=round(dur, 3),
                    text=phrase,
                    language_code=lang_code,
                    language_name=get_language_display_name(lang_code),
                )
            ]

        english_phrases = [p for code, p in self._phrases if code == "en"]
        phrase = english_phrases[idx % len(english_phrases)]
        return [
            LocalTranscriptionSpan(
                local_start=0.0,
                local_end=round(dur, 3),
                text=phrase,
                language_code="en",
                language_name="English",
            )
        ]


TIMESTAMP_TAG_RE = re.compile(r"<\|(\d+(?:\.\d+)?)\|>")


def parse_whisper_timestamped_text(
    decoded_with_timestamps: str,
    chunk_duration: float,
    language_code: Optional[str] = None,
) -> List[LocalTranscriptionSpan]:
    """Parse Whisper decoded output containing <|0.00|> timestamp tokens into spans."""
    matches = list(TIMESTAMP_TAG_RE.finditer(decoded_with_timestamps))
    lang_name = get_language_display_name(language_code)

    # Strip any special non-timestamp tags like <|startoftranscript|>, <|en|>, <|transcribe|>, <|endoftext|>
    def _clean_special(s: str) -> str:
        cleaned = re.sub(r"<\|[^|>]+\|>", " ", s)
        return re.sub(r"\s+", " ", cleaned).strip()

    if len(matches) < 2:
        plain = _clean_special(decoded_with_timestamps)
        if not plain:
            return []
        return [
            LocalTranscriptionSpan(
                local_start=0.0,
                local_end=round(chunk_duration, 3),
                text=plain,
                language_code=language_code,
                language_name=lang_name,
            )
        ]

    spans: List[LocalTranscriptionSpan] = []
    for i in range(len(matches) - 1):
        t_start = float(matches[i].group(1))
        t_end = float(matches[i + 1].group(1))
        between = decoded_with_timestamps[matches[i].end() : matches[i + 1].start()]
        txt = _clean_special(between)
        if txt and t_end >= t_start:
            clamped_start = min(chunk_duration, max(0.0, t_start))
            clamped_end = min(chunk_duration, max(clamped_start, t_end))
            if clamped_end <= clamped_start:
                clamped_end = min(chunk_duration, clamped_start + 0.1)
            spans.append(
                LocalTranscriptionSpan(
                    local_start=round(clamped_start, 3),
                    local_end=round(clamped_end, 3),
                    text=txt,
                    language_code=language_code,
                    language_name=lang_name,
                )
            )

    # Capture trailing text after final timestamp tag if any
    tail_txt = _clean_special(decoded_with_timestamps[matches[-1].end() :])
    if tail_txt:
        t_last = min(chunk_duration, max(0.0, float(matches[-1].group(1))))
        if chunk_duration > t_last:
            spans.append(
                LocalTranscriptionSpan(
                    local_start=round(t_last, 3),
                    local_end=round(chunk_duration, 3),
                    text=tail_txt,
                    language_code=language_code,
                    language_name=lang_name,
                )
            )

    if not spans:
        plain = _clean_special(decoded_with_timestamps)
        if plain:
            spans.append(
                LocalTranscriptionSpan(
                    local_start=0.0,
                    local_end=round(chunk_duration, 3),
                    text=plain,
                    language_code=language_code,
                    language_name=lang_name,
                )
            )
    return spans


class HuggingFaceWhisperBackend:
    """Hugging Face Transformers Whisper backend supporting baseline, full/LoRA
    fine-tuned checkpoints, and Bonus Multilingual Auto-Language recognition.
    """

    def __init__(
        self,
        model_id_or_path: str = BASELINE_WHISPER_MODEL,
        base_model_id: str = BASELINE_WHISPER_MODEL,
        multilingual: bool = False,
        target_language: Optional[str] = None,
        num_beams: int = 1,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.multilingual = multilingual
        self.target_language = target_language
        self.num_beams = max(1, int(num_beams))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        path_obj = Path(model_id_or_path)
        is_lora_dir = path_obj.is_dir() and (path_obj / "adapter_config.json").exists()

        if is_lora_dir:
            from peft import PeftModel  # type: ignore

            adapter_cfg = json.loads(
                (path_obj / "adapter_config.json").read_text(encoding="utf-8")
            )
            resolved_base = adapter_cfg.get("base_model_name_or_path") or base_model_id
            # Load processor from adapter folder if saved there, else from base model
            proc_source = (
                str(path_obj)
                if (path_obj / "preprocessor_config.json").exists()
                else resolved_base
            )
            self.processor = WhisperProcessor.from_pretrained(proc_source)
            base_model = WhisperForConditionalGeneration.from_pretrained(
                resolved_base, torch_dtype=self.dtype
            )
            peft_model = PeftModel.from_pretrained(base_model, str(path_obj))
            # Fold LoRA low-rank matrices directly into base linear weights for zero-overhead inference
            self.model = (
                peft_model.merge_and_unload()
                if hasattr(peft_model, "merge_and_unload")
                else peft_model
            )
        else:
            if path_obj.exists() or "/" in model_id_or_path:
                proc_source = (
                    str(path_obj)
                    if (path_obj.is_dir() and (path_obj / "preprocessor_config.json").exists())
                    else (model_id_or_path if not path_obj.is_dir() else base_model_id)
                )
                self.processor = WhisperProcessor.from_pretrained(proc_source)
                self.model = WhisperForConditionalGeneration.from_pretrained(
                    model_id_or_path, torch_dtype=self.dtype
                )
            else:
                raise FileNotFoundError(
                    f"Whisper checkpoint not found at '{model_id_or_path}'. "
                    f"Train on Colab first or select Baseline Whisper."
                )

        self.model.to(self.device)
        self.model.eval()

    def _detect_chunk_language(self, input_features) -> str:
        """Automatically detect language token from log-Mel input features."""
        torch = self.torch
        with torch.no_grad():
            if hasattr(self.model, "detect_language"):
                try:
                    lang_token_ids = self.model.detect_language(input_features)
                    tok_id = int(lang_token_ids[0])
                    tok_str = self.processor.tokenizer. convert_ids_to_tokens(tok_id)
                    return tok_str.replace("<|", "").replace("|>", "").strip().lower()
                except Exception:
                    pass

            # Universal fallback across all Transformers versions: inspect first-step logits
            lang_to_id: Dict[str, int] = getattr(
                self.processor.tokenizer, "lang_to_id", {}
            )
            start_id = self.model.config.decoder_start_token_id
            decoder_input_ids = torch.tensor([[start_id]], device=self.device)
            outputs = self.model(
                input_features=input_features, decoder_input_ids=decoder_input_ids
            )
            logits = outputs.logits[0, -1]
            if lang_to_id:
                best_tok, best_score = "en", float("-inf")
                for tok, idx in lang_to_id.items():
                    score = float(logits[idx].item())
                    if score > best_score:
                        best_score = score
                        best_tok = tok
                return best_tok.replace("<|", "").replace("|>", "").strip().lower()
        return "en"

    def transcribe_chunk_audio(
        self,
        chunk_audio: np.ndarray,
        sr: int = TARGET_SAMPLE_RATE,
    ) -> List[LocalTranscriptionSpan]:
        torch = self.torch
        dur = len(chunk_audio) / float(sr) if sr > 0 else 0.0
        if dur <= 0.05:
            return []

        inputs = self.processor(
            chunk_audio,
            sampling_rate=sr,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(device=self.device, dtype=self.dtype)

        detected_lang = "en"
        gen_kwargs: Dict[str, object] = {"num_beams": self.num_beams}

        if self.multilingual:
            detected_lang = self._detect_chunk_language(input_features)
            out_lang = (
                self.target_language.strip().lower()
                if self.target_language
                else detected_lang
            )
            if self.target_language and out_lang == "en" and detected_lang != "en":
                gen_kwargs["language"] = detected_lang
                gen_kwargs["task"] = "translate"
            else:
                gen_kwargs["language"] = out_lang
                gen_kwargs["task"] = "transcribe"
        else:
            # English-only checkpoint (openai/whisper-small.en or AMI fine-tuned)
            if getattr(self.model.config, "forced_decoder_ids", None) is not None:
                pass

        with torch.no_grad():
            generated_ids = self.model.generate(input_features, **gen_kwargs)

        # Decode checking if timestamp tokens were emitted
        raw_decoded = self.processor.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=False,
            decode_with_timestamps=True,
        )[0]

        if TIMESTAMP_TAG_RE.search(raw_decoded):
            return parse_whisper_timestamped_text(
                raw_decoded, chunk_duration=dur, language_code=detected_lang
            )

        clean_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        if not clean_text:
            return []

        return [
            LocalTranscriptionSpan(
                local_start=0.0,
                local_end=round(dur, 3),
                text=clean_text,
                language_code=detected_lang,
                language_name=get_language_display_name(detected_lang),
            )
        ]


# ---------------------------------------------------------------------------
# Timestamp Mapping & Boundary Text Deduplication
# ---------------------------------------------------------------------------

_WORD_NORM_RE = re.compile(r"[^\w']+")


def _norm_word(word: str) -> str:
    return _WORD_NORM_RE.sub("", word.lower()).strip("'")


def convert_local_to_meeting_timestamps(
    chunk: SpeechChunk,
    local_spans: Sequence[LocalTranscriptionSpan],
) -> List[TranscribedSegment]:
    """Convert chunk-local [local_start, local_end] into global meeting timestamps."""
    segments: List[TranscribedSegment] = []
    for span in local_spans:
        txt = re.sub(r"\s+", " ", span.text).strip()
        if not txt:
            continue
        g_start = chunk.start_time + max(0.0, span.local_start)
        g_end = min(chunk.end_time, chunk.start_time + max(span.local_start, span.local_end))
        if g_end <= g_start:
            g_end = chunk.end_time
        segments.append(
            TranscribedSegment(
                start_time=round(g_start, 3),
                end_time=round(g_end, 3),
                text=txt,
                chunk_index=chunk.chunk_index,
                language_code=span.language_code,
                language_name=span.language_name,
            )
        )
    return segments


def deduplicate_chunk_boundaries(
    segments: Sequence[TranscribedSegment],
    max_boundary_gap_sec: float = 1.2,
    max_ngram: int = 12,
) -> List[TranscribedSegment]:
    """Remove repeated words/phrases across consecutive speech chunk boundaries.

    When a continuous utterance is split across adjacent VAD chunks (or chunks with
    slight boundary overlap), Whisper often transcribes boundary words at the tail of
    chunk k and again at the head of chunk k+1. This function finds the longest exact
    normalized suffix-prefix word match (up to max_ngram words) across consecutive
    chunks and trims the duplicate prefix from the second segment.
    """
    if not segments:
        return []

    deduped: List[TranscribedSegment] = [
        TranscribedSegment(
            start_time=segments[0].start_time,
            end_time=segments[0].end_time,
            text=segments[0].text,
            chunk_index=segments[0].chunk_index,
            language_code=segments[0].language_code,
            language_name=segments[0].language_name,
        )
    ]

    for curr in segments[1:]:
        prev = deduped[-1]
        curr_words = curr.text.split()
        prev_words = prev.text.split()
        gap = curr.start_time - prev.end_time

        overlap_k = 0
        if (
            prev_words
            and curr_words
            and curr.chunk_index != prev.chunk_index
            and gap <= max_boundary_gap_sec
        ):
            prev_norm = [_norm_word(w) for w in prev_words]
            curr_norm = [_norm_word(w) for w in curr_words]
            limit = min(max_ngram, len(prev_norm), len(curr_norm))

            for k in range(limit, 0, -1):
                suffix = prev_norm[-k:]
                prefix = curr_norm[:k]
                if not all(suffix):
                    continue
                if suffix == prefix:
                    # For a 1-word match, require tight temporal proximity (<= 0.35s)
                    # so normal cross-sentence repetition isn't falsely stripped.
                    if k == 1 and gap > 0.35:
                        continue
                    overlap_k = k
                    break

        if overlap_k > 0:
            remaining_words = curr_words[overlap_k:]
            if not remaining_words:
                continue
            frac_removed = overlap_k / float(len(curr_words))
            adjusted_start = max(
                curr.start_time,
                min(
                    curr.end_time - 0.05,
                    max(curr.start_time, prev.end_time)
                    if gap < 0
                    else curr.start_time + curr.duration * frac_removed * 0.5,
                ),
            )
            deduped.append(
                TranscribedSegment(
                    start_time=round(adjusted_start, 3),
                    end_time=curr.end_time,
                    text=" ".join(remaining_words),
                    chunk_index=curr.chunk_index,
                    language_code=curr.language_code,
                    language_name=curr.language_name,
                )
            )
        else:
            deduped.append(
                TranscribedSegment(
                    start_time=curr.start_time,
                    end_time=curr.end_time,
                    text=curr.text,
                    chunk_index=curr.chunk_index,
                    language_code=curr.language_code,
                    language_name=curr.language_name,
                )
            )

    return deduped


class WhisperTranscriber:
    """High-level transcriber converting VAD speech chunks into meeting-timestamped,
    boundary-deduplicated TranscribedSegments.
    """

    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        backend: Optional[ASRBackend] = None,
    ) -> None:
        self.config = config or ASRConfig()
        self.backend: ASRBackend = backend or self._build_backend()

    def _build_backend(self) -> ASRBackend:
        mode = self.config.model_mode.strip().lower()
        if mode == "dummy":
            return DummyASRBackend(multilingual=False)
        if mode == "dummy_multilingual":
            return DummyASRBackend(multilingual=True)
        if mode == "baseline":
            return HuggingFaceWhisperBackend(
                model_id_or_path=self.config.baseline_model_id,
                base_model_id=self.config.baseline_model_id,
                multilingual=False,
                num_beams=self.config.num_beams,
            )
        if mode == "finetuned":
            return HuggingFaceWhisperBackend(
                model_id_or_path=self.config.finetuned_model_path,
                base_model_id=self.config.baseline_model_id,
                multilingual=False,
                num_beams=self.config.num_beams,
            )
        if mode == "multilingual":
            return HuggingFaceWhisperBackend(
                model_id_or_path=self.config.multilingual_model_id,
                base_model_id=self.config.multilingual_model_id,
                multilingual=True,
                target_language=self.config.target_language,
                num_beams=self.config.num_beams,
            )
        raise ValueError(
            f"Unsupported ASR model_mode '{self.config.model_mode}'. "
            f"Expected 'baseline', 'finetuned', 'multilingual', or 'dummy'."
        )

    def transcribe_chunks(
        self,
        audio: np.ndarray,
        chunks: Sequence[SpeechChunk],
        sr: int = TARGET_SAMPLE_RATE,
    ) -> List[TranscribedSegment]:
        """Transcribe every VAD chunk, map to meeting timeline, and deduplicate boundaries."""
        if audio.size == 0 or not chunks:
            return []

        raw_segments: List[TranscribedSegment] = []
        for chunk in chunks:
            s_idx, e_idx = chunk.slice_samples(sr=sr)
            s_idx = min(audio.size, max(0, s_idx))
            e_idx = min(audio.size, max(s_idx, e_idx))
            chunk_wav = audio[s_idx:e_idx]
            if chunk_wav.size == 0:
                continue

            local_spans = self.backend.transcribe_chunk_audio(chunk_wav, sr=sr)
            raw_segments.extend(convert_local_to_meeting_timestamps(chunk, local_spans))

        return deduplicate_chunk_boundaries(
            raw_segments,
            max_boundary_gap_sec=self.config.dedup_boundary_gap_sec,
            max_ngram=self.config.dedup_max_ngram,
        )
