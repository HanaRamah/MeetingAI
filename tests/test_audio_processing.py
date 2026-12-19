"""Unit tests for audio loading (stereo->mono, resampling to 16 kHz, normalization),
invalid/empty audio error handling, acoustic features/plots, and energy-based VAD.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import wavfile as scipy_wavfile

from src.audio_processing import (
    AudioLoadError,
    compute_log_spectrogram,
    compute_mfcc,
    detect_speech_vad,
    load_audio_mono_16k,
    plot_mfcc,
    plot_spectrogram,
    plot_waveform,
)
from src.config import VADConfig


def test_stereo_44k_to_mono_16k_and_normalization(tmp_path: Path) -> None:
    orig_sr = 44100
    duration = 3.0
    t = np.arange(int(orig_sr * duration), dtype=np.float32) / float(orig_sr)
    left = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.15 * np.cos(2 * np.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=1)

    wav_path = tmp_path / "stereo_44k.wav"
    scipy_wavfile.write(str(wav_path), orig_sr, (stereo * 32767.0).astype(np.int16))

    mono_16k, sr = load_audio_mono_16k(wav_path)
    assert sr == 16000
    assert mono_16k.ndim == 1
    # Timeline preserved (~3.0 seconds = 48000 samples)
    assert abs(mono_16k.size / float(sr) - duration) < 0.02
    # Peak amplitude normalized to ~1.0
    assert abs(float(np.max(np.abs(mono_16k))) - 1.0) < 1e-3


def test_invalid_and_empty_audio_handling(tmp_path: Path) -> None:
    # 1. Missing file
    with pytest.raises(AudioLoadError):
        load_audio_mono_16k(tmp_path / "nonexistent.wav")

    # 2. Empty 0-byte WAV
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    with pytest.raises(AudioLoadError):
        load_audio_mono_16k(empty_wav)

    # 3. Unsupported file format
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an audio file", encoding="utf-8")
    with pytest.raises(AudioLoadError):
        load_audio_mono_16k(bad_ext)

    # 4. Corrupt WAV header bytes
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF1234NOT_A_VALID_WAV_STREAM")
    with pytest.raises(AudioLoadError):
        load_audio_mono_16k(corrupt_wav)


def test_silent_audio_returns_zero_vad_chunks(tmp_path: Path) -> None:
    sr = 16000
    silence = np.zeros(sr * 4, dtype=np.int16)
    silent_path = tmp_path / "silent.wav"
    scipy_wavfile.write(str(silent_path), sr, silence)

    audio, out_sr = load_audio_mono_16k(silent_path)
    assert out_sr == 16000
    assert float(np.max(np.abs(audio))) == 0.0

    chunks = detect_speech_vad(audio, config=VADConfig(energy_threshold=0.02))
    assert chunks == []


def test_energy_vad_merge_and_30s_chunk_splitting() -> None:
    sr = 16000
    # 72 seconds total:
    #   [1.0 - 2.0] and [2.2 - 3.5] separated by 0.2s (< 0.4s merge_gap -> merged into [1.0 - 3.5])
    #   [5.0 - 70.0] continuous 65-second speech (> 30s -> must split into <= 30s chunks)
    total_sec = 72.0
    t = np.arange(int(sr * total_sec), dtype=np.float32) / float(sr)
    audio = np.zeros_like(t)

    m1 = (t >= 1.0) & (t <= 2.0)
    m2 = (t >= 2.2) & (t <= 3.5)
    m_long = (t >= 5.0) & (t <= 70.0)
    audio[m1] = 0.8 * np.sin(2 * np.pi * 300.0 * t[m1])
    audio[m2] = 0.8 * np.sin(2 * np.pi * 300.0 * t[m2])
    audio[m_long] = 0.8 * np.sin(2 * np.pi * 300.0 * t[m_long])

    cfg = VADConfig(
        energy_threshold=0.05,
        merge_gap_sec=0.40,
        max_chunk_sec=30.0,
        chunk_overlap_sec=0.30,
    )
    chunks = detect_speech_vad(audio, config=cfg)

    assert len(chunks) >= 4
    # First two nearby bursts merged into a single ~2.5s chunk
    assert abs(chunks[0].start_time - 1.0) < 0.05
    assert abs(chunks[0].end_time - 3.5) < 0.05
    # Every chunk strictly respects <= 30.0 seconds maximum duration
    for ch in chunks:
        assert 0.0 < ch.duration <= 30.0


def test_acoustic_features_and_plots(synthetic_two_speaker_wav: Path) -> None:
    audio, sr = load_audio_mono_16k(synthetic_two_speaker_wav)
    chunks = detect_speech_vad(audio)

    spec_db, freqs, spec_times = compute_log_spectrogram(audio, sr=sr)
    assert spec_db.ndim == 2
    assert spec_db.shape[0] == freqs.size
    assert spec_db.shape[1] == spec_times.size

    mfccs, mfcc_times = compute_mfcc(audio, sr=sr, n_mfcc=13)
    assert mfccs.shape[0] == 13
    assert mfccs.shape[1] == mfcc_times.size

    for fig in (
        plot_waveform(audio, sr=sr, vad_chunks=chunks),
        plot_spectrogram(audio, sr=sr),
        plot_mfcc(audio, sr=sr, n_mfcc=13),
    ):
        assert fig is not None
        plt.close(fig)
