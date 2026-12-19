"""Centralized configuration, AMI fixed splits, and hyperparameters for MeetingAI."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Optional Google Drive persistent root (set MEETINGAI_DRIVE_DIR=/content/drive/MyDrive/MeetingAI on Colab)
_PERSISTENT_ROOT = Path(
    os.environ.get("MEETINGAI_DRIVE_DIR", str(PROJECT_ROOT))
).resolve()

# Default directory paths matching project specification
# Large raw WAVs can live on fast Colab SSD (or Drive via --audio-dir), while
# manifests, checkpoints, and evaluation outputs persist to Google Drive when MEETINGAI_DRIVE_DIR is set.
AUDIO_DIR = Path(os.environ.get("MEETINGAI_AUDIO_DIR", str(PROJECT_ROOT / "audio")))
ANNOTATIONS_DIR = Path(
    os.environ.get("MEETINGAI_ANNOTATIONS_DIR", str(_PERSISTENT_ROOT / "annotations"))
)
DATA_DIR = _PERSISTENT_ROOT / "data"
CLIPS_DIR = Path(os.environ.get("MEETINGAI_CLIPS_DIR", str(DATA_DIR / "clips")))
MANIFESTS_DIR = DATA_DIR / "manifests"
CHECKPOINTS_DIR = Path(
    os.environ.get("MEETINGAI_CHECKPOINTS_DIR", str(_PERSISTENT_ROOT / "checkpoints"))
)
DEFAULT_FINETUNED_DIR = CHECKPOINTS_DIR / "whisper-small-en-ami-best"
ECAPA_SAVEDIR = CHECKPOINTS_DIR / "spkrec-ecapa-voxceleb"
OUTPUTS_DIR = _PERSISTENT_ROOT / "outputs"

# AMI Corpus URLs (used ONLY by scripts/download_ami.py on Colab/remote)
AMI_HEADSET_AUDIO_BASE_URL = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/"
)
AMI_MIRROR_FALLBACK_URL_TEMPLATE = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting_id}/audio/{meeting_id}.Mix-Headset.wav"
)
AMI_HF_MIRROR_URL_TEMPLATE = (
    "https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/main/amicorpus/{meeting_id}/audio/{meeting_id}.Mix-Headset.wav"
)
AMI_ANNOTATIONS_ZIP_URL = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
)

# Required model identifiers (Section 4 & Section 8 Bonus)
BASELINE_WHISPER_MODEL = "openai/whisper-small.en"
MULTILINGUAL_WHISPER_MODEL = "openai/whisper-small"
SPEAKER_EMBEDDING_MODEL = "speechbrain/spkrec-ecapa-voxceleb"

# Optional target language override for Bonus Multilingual mode.
# When None (default), each chunk's language is automatically detected and transcribed
# in that detected language (zero manual language selection). Set via environment
# variable MEETINGAI_TARGET_LANGUAGE (e.g. "en") if forced target-language output is desired.
MULTILINGUAL_TARGET_LANGUAGE: Optional[str] = os.environ.get(
    "MEETINGAI_TARGET_LANGUAGE", None
)

# Audio constants
TARGET_SAMPLE_RATE = 16000
MAX_CLIP_DURATION_SEC = 30.0
MEETING_PARTS = ("a", "b", "c", "d")
DEFAULT_SPEAKER_CODES = ("A", "B", "C", "D")

# Fixed AMI Edinburgh Scenario-Only Split (Section 2)
TRAIN_SESSIONS: List[str] = [
    "ES2002",
    "ES2005",
    "ES2006",
    "ES2007",
    "ES2008",
    "ES2009",
    "ES2010",
    "ES2012",
    "ES2013",
    "ES2015",
    "ES2016",
]  # 11 sessions * 4 parts = 44 recordings

VAL_SESSIONS: List[str] = [
    "ES2003",
    "ES2011",
]  # 2 sessions * 4 parts = 8 recordings

TEST_SESSIONS: List[str] = [
    "ES2004",
    "ES2014",
]  # 2 sessions * 4 parts = 8 recordings

ALL_SESSIONS: List[str] = sorted(TRAIN_SESSIONS + VAL_SESSIONS + TEST_SESSIONS)


def expand_sessions_to_meetings(sessions: List[str]) -> List[str]:
    """Expand session IDs (e.g. 'ES2002') into 4 part IDs ('ES2002a'..'ES2002d')."""
    return [f"{session}{part}" for session in sessions for part in MEETING_PARTS]


TRAIN_MEETINGS: List[str] = expand_sessions_to_meetings(TRAIN_SESSIONS)  # 44
VAL_MEETINGS: List[str] = expand_sessions_to_meetings(VAL_SESSIONS)      # 8
TEST_MEETINGS: List[str] = expand_sessions_to_meetings(TEST_SESSIONS)    # 8
ALL_MEETINGS: List[str] = expand_sessions_to_meetings(ALL_SESSIONS)      # 60

SPLIT_TO_MEETINGS: Dict[str, List[str]] = {
    "train": TRAIN_MEETINGS,
    "validation": VAL_MEETINGS,
    "test": TEST_MEETINGS,
}


def get_split_for_meeting(meeting_id: str) -> str:
    """Return 'train', 'validation', or 'test' for an AMI meeting ID (e.g. 'ES2002a')."""
    for split_name, meetings in SPLIT_TO_MEETINGS.items():
        if meeting_id in meetings:
            return split_name
    raise ValueError(
        f"Unknown AMI Edinburgh Scenario meeting ID '{meeting_id}'. "
        f"Expected one of ES2002a..ES2016d."
    )


def export_splits_json(output_path: Path | str) -> Dict[str, object]:
    """Export official split IDs to JSON for project submission (Section 7)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "corpus": "AMI Meeting Corpus - Edinburgh Scenario Meetings (ES2002-ES2016)",
        "total_recordings": len(ALL_MEETINGS),
        "counts": {
            "train": len(TRAIN_MEETINGS),
            "validation": len(VAL_MEETINGS),
            "test": len(TEST_MEETINGS),
        },
        "sessions": {
            "train": TRAIN_SESSIONS,
            "validation": VAL_SESSIONS,
            "test": TEST_SESSIONS,
        },
        "meetings": SPLIT_TO_MEETINGS,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


@dataclass
class VADConfig:
    """Configuration for short-frame energy-based Voice Activity Detection."""

    sample_rate: int = TARGET_SAMPLE_RATE
    frame_duration_ms: float = 25.0
    hop_duration_ms: float = 10.0
    energy_threshold: float = 0.025
    merge_gap_sec: float = 0.40
    min_speech_sec: float = 0.25
    max_chunk_sec: float = MAX_CLIP_DURATION_SEC
    chunk_overlap_sec: float = 0.30
    split_search_window_sec: float = 4.0


@dataclass
class DiarizationConfig:
    """Configuration for frozen ECAPA-TDNN windowing and K-means clustering."""

    num_speakers: int = 4
    window_sec: float = 1.5
    hop_sec: float = 0.75
    min_window_sec: float = 0.25
    merge_turn_gap_sec: float = 0.45
    random_state: int = 42
    embedding_model_id: str = SPEAKER_EMBEDDING_MODEL
    savedir: str = str(ECAPA_SAVEDIR)


@dataclass
class ASRConfig:
    """Configuration for Whisper speech recognition (baseline, fine-tuned, multilingual)."""

    model_mode: str = "baseline"  # 'baseline', 'finetuned', 'multilingual', or 'dummy'
    baseline_model_id: str = BASELINE_WHISPER_MODEL
    finetuned_model_path: str = str(DEFAULT_FINETUNED_DIR)
    multilingual_model_id: str = MULTILINGUAL_WHISPER_MODEL
    target_language: Optional[str] = MULTILINGUAL_TARGET_LANGUAGE
    num_beams: int = 1
    batch_size: int = 8
    dedup_boundary_gap_sec: float = 1.2
    dedup_max_ngram: int = 12


@dataclass
class FineTuningConfig:
    """Configuration for Whisper fine-tuning on AMI (Full or LoRA)."""

    base_model_id: str = BASELINE_WHISPER_MODEL
    output_dir: str = str(DEFAULT_FINETUNED_DIR)
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True
    logging_steps: int = 25
    max_label_length: int = 448
    save_total_limit: int = 3
    auto_resume: bool = True
    reuse_completed: bool = True
    seed: int = 42

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
