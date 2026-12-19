"""Shared synthetic fixtures (WAVs, AMI NITE XMLs, and offline WhisperProcessor mock)
for testing the entire MeetingAI repository without downloading datasets or models.
"""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pytest
import torch
from scipy.io import wavfile as scipy_wavfile


@pytest.fixture()
def synthetic_two_speaker_wav(tmp_path: Path) -> Path:
    """Create a 12-second 16 kHz WAV containing two distinct synthetic speakers:
      - [0.5s - 4.5s]: Low-frequency harmonic speaker (220 Hz)
      - [4.5s - 6.0s]: Silence
      - [6.0s - 10.5s]: High-frequency harmonic speaker (1400 Hz)
    """
    sr = 16000
    duration = 12.0
    t = np.arange(int(sr * duration), dtype=np.float32) / float(sr)
    wav = np.zeros_like(t)

    mask_spk1 = (t >= 0.5) & (t <= 4.5)
    wav[mask_spk1] = 0.6 * np.sin(2 * np.pi * 220.0 * t[mask_spk1]) + 0.2 * np.sin(
        2 * np.pi * 440.0 * t[mask_spk1]
    )

    mask_spk2 = (t >= 6.0) & (t <= 10.5)
    wav[mask_spk2] = 0.6 * np.sin(2 * np.pi * 1400.0 * t[mask_spk2]) + 0.2 * np.sin(
        2 * np.pi * 2800.0 * t[mask_spk2]
    )

    out_path = tmp_path / "synthetic_meeting.wav"
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    scipy_wavfile.write(str(out_path), sr, pcm16)
    return out_path


@pytest.fixture()
def synthetic_ami_workspace(tmp_path: Path) -> Dict[str, Path]:
    """Create a miniature AMI corpus directory with realistic NITE v1.6.2 XMLs
    (words/, segments/, corpusResources/) and a 50-second Mix-Headset WAV for ES2002a.
    """
    audio_dir = tmp_path / "audio"
    annotations_dir = tmp_path / "annotations"
    words_dir = annotations_dir / "words"
    segments_dir = annotations_dir / "segments"
    resources_dir = annotations_dir / "corpusResources"

    for d in (audio_dir, words_dir, segments_dir, resources_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create 50-second synthetic 16 kHz meeting audio for ES2002a
    sr = 16000
    t = np.arange(50 * sr, dtype=np.float32) / float(sr)
    sig = 0.4 * np.sin(2 * np.pi * 300.0 * t)
    scipy_wavfile.write(
        str(audio_dir / "ES2002a.Mix-Headset.wav"),
        sr,
        (sig * 32767.0).astype(np.int16),
    )

    # corpusResources/meetings.xml
    (resources_dir / "meetings.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/" nite:id="meetings">
  <speaker nite:id="spk_a" observation="ES2002a" nxt_agent="A" global_name="MEE001"/>
  <speaker nite:id="spk_b" observation="ES2002a" nxt_agent="B" global_name="FEE002"/>
</nite:root>
""",
        encoding="utf-8",
    )

    # ES2002a.A.words.xml (includes vocalsound at start of range, punctuation,
    # overlapping segment [8.0..10.5], vocalsound-only segment, and >30s segment [12.0..46.0])
    (words_dir / "ES2002a.A.words.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/" nite:id="ES2002a.A.words">
  <vocalsound nite:id="ES2002a.A.words0" starttime="1.00" endtime="1.20" type="breath"/>
  <w nite:id="ES2002a.A.words1" starttime="1.20" endtime="1.80">Hello</w>
  <w nite:id="ES2002a.A.words2" starttime="1.85" endtime="2.50">team</w>
  <w nite:id="ES2002a.A.words3" starttime="2.50" endtime="2.55" punc="true">.</w>
  <w nite:id="ES2002a.A.words4" starttime="8.00" endtime="9.20">Overlapping</w>
  <w nite:id="ES2002a.A.words5" starttime="9.25" endtime="10.50">speech</w>
  <vocalsound nite:id="ES2002a.A.words6" starttime="11.00" endtime="11.60" type="laugh"/>
  <w nite:id="ES2002a.A.words7" starttime="12.00" endtime="25.00">First</w>
  <w nite:id="ES2002a.A.words8" starttime="25.50" endtime="38.00">long</w>
  <w nite:id="ES2002a.A.words9" starttime="38.50" endtime="46.00">discussion</w>
</nite:root>
""",
        encoding="utf-8",
    )

    (segments_dir / "ES2002a.A.segments.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/" nite:id="ES2002a.A.segs">
  <segment nite:id="ES2002a.sync.1" transcriber_start="1.00" transcriber_end="2.55">
    <nite:child href="ES2002a.A.words.xml#id(ES2002a.A.words0)..id(ES2002a.A.words3)"/>
  </segment>
  <segment nite:id="ES2002a.sync.2" transcriber_start="8.00" transcriber_end="10.50">
    <nite:child href="ES2002a.A.words.xml#id(ES2002a.A.words4)..id(ES2002a.A.words5)"/>
  </segment>
  <segment nite:id="ES2002a.sync.3" transcriber_start="11.00" transcriber_end="11.60">
    <nite:child href="ES2002a.A.words.xml#id(ES2002a.A.words6)"/>
  </segment>
  <segment nite:id="ES2002a.sync.4" transcriber_start="12.00" transcriber_end="46.00">
    <nite:child href="ES2002a.A.words.xml#id(ES2002a.A.words7)..id(ES2002a.A.words9)"/>
  </segment>
</nite:root>
""",
        encoding="utf-8",
    )

    # ES2002a.B.words.xml & segments.xml (clean segment [4.0..6.5] + overlapping [9.0..10.8])
    (words_dir / "ES2002a.B.words.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/" nite:id="ES2002a.B.words">
  <w nite:id="ES2002a.B.words0" starttime="4.00" endtime="5.10">Good</w>
  <w nite:id="ES2002a.B.words1" starttime="5.15" endtime="6.50">morning</w>
  <w nite:id="ES2002a.B.words2" starttime="9.00" endtime="10.80">Interrupting</w>
</nite:root>
""",
        encoding="utf-8",
    )

    (segments_dir / "ES2002a.B.segments.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/" nite:id="ES2002a.B.segs">
  <segment nite:id="ES2002a.B.sync.1" transcriber_start="4.00" transcriber_end="6.50">
    <nite:child href="ES2002a.B.words.xml#id(ES2002a.B.words0)..id(ES2002a.B.words1)"/>
  </segment>
  <segment nite:id="ES2002a.B.sync.2" transcriber_start="9.00" transcriber_end="10.80">
    <nite:child href="ES2002a.B.words.xml#id(ES2002a.B.words2)"/>
  </segment>
</nite:root>
""",
        encoding="utf-8",
    )

    return {
        "root": tmp_path,
        "audio_dir": audio_dir,
        "annotations_dir": annotations_dir,
        "clips_dir": tmp_path / "clips",
        "manifests_dir": tmp_path / "manifests",
    }


class DummyFeatureExtractor:
    """In-memory WhisperFeatureExtractor mock returning (80, 3000) log-Mel arrays."""

    def __call__(self, audio: np.ndarray, sampling_rate: int = 16000) -> SimpleNamespace:
        mel = np.zeros((1, 80, 3000), dtype=np.float32)
        n_frames = min(3000, max(1, len(audio) // 160))
        mel[0, 0, :n_frames] = 0.5
        return SimpleNamespace(input_features=mel)

    def pad(
        self, features: Sequence[Dict[str, object]], return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        stacked = np.stack(
            [np.asarray(f["input_features"], dtype=np.float32) for f in features],
            axis=0,
        )
        return {"input_features": torch.from_numpy(stacked)}


class _DummyBatchEncoding(dict):
    """Mimics HuggingFace BatchEncoding (supports both dict['k'] and obj.k)."""

    def __getattr__(self, key: str) -> object:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class DummyTokenizer:
    """In-memory WhisperTokenizer mock with BOS=50257, EOS=50256, PAD=50256."""

    bos_token_id = 50257
    eos_token_id = 50256
    pad_token_id = 50256

    def __init__(self) -> None:
        self._word_to_id: Dict[str, int] = {}
        self._id_to_word: Dict[int, str] = {}

    def _encode_word(self, w: str) -> int:
        key = w.lower()
        if key not in self._word_to_id:
            new_id = 100 + len(self._word_to_id)
            self._word_to_id[key] = new_id
            self._id_to_word[new_id] = w
        return self._word_to_id[key]

    def __call__(
        self, text: str, truncation: bool = True, max_length: int = 448
    ) -> _DummyBatchEncoding:
        words = text.strip().split()
        ids = [self.bos_token_id] + [self._encode_word(w) for w in words]
        ids = ids[: max_length - 1] + [self.eos_token_id]
        return _DummyBatchEncoding(input_ids=ids)

    def pad(
        self, label_features: Sequence[Dict[str, Sequence[int]]], return_tensors: str = "pt"
    ) -> _DummyBatchEncoding:
        max_len = max(len(f["input_ids"]) for f in label_features)
        batch_ids: List[List[int]] = []
        batch_mask: List[List[int]] = []
        for f in label_features:
            seq = list(f["input_ids"])
            pad_n = max_len - len(seq)
            batch_ids.append(seq + [self.pad_token_id] * pad_n)
            batch_mask.append([1] * len(seq) + [0] * pad_n)
        return _DummyBatchEncoding(
            input_ids=torch.tensor(batch_ids, dtype=torch.long),
            attention_mask=torch.tensor(batch_mask, dtype=torch.long),
        )

    def batch_decode(
        self, token_ids: Sequence[Sequence[int]], skip_special_tokens: bool = True
    ) -> List[str]:
        special = {self.bos_token_id, self.eos_token_id, self.pad_token_id}
        decoded: List[str] = []
        for seq in token_ids:
            words = [
                self._id_to_word.get(int(t), "unk")
                for t in seq
                if (not skip_special_tokens or int(t) not in special)
            ]
            decoded.append(" ".join(words))
        return decoded


@pytest.fixture()
def dummy_whisper_processor() -> SimpleNamespace:
    return SimpleNamespace(
        feature_extractor=DummyFeatureExtractor(),
        tokenizer=DummyTokenizer(),
    )
