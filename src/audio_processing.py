"""Audio preprocessing, acoustic feature extraction (Waveform, Spectrogram, MFCC),
visualization, and short-frame energy-based Voice Activity Detection (VAD).
"""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft as scipy_fft
from scipy import signal as scipy_signal
from scipy.io import wavfile as scipy_wavfile

from src.config import MAX_CLIP_DURATION_SEC, TARGET_SAMPLE_RATE, VADConfig

try:
    import librosa  # type: ignore
    HAS_LIBROSA = True
except ImportError:
    librosa = None
    HAS_LIBROSA = False

try:
    import soundfile as sf  # type: ignore
    HAS_SOUNDFILE = True
except ImportError:
    sf = None
    HAS_SOUNDFILE = False


SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3"}


class AudioLoadError(ValueError):
    """Raised when an audio file is missing, empty, unsupported, or corrupt."""


@dataclass(frozen=True)
class SpeechChunk:
    """A detected speech chunk with exact start/end timestamps on the original timeline."""

    chunk_index: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    def slice_samples(self, sr: int = TARGET_SAMPLE_RATE) -> Tuple[int, int]:
        start_sample = max(0, int(round(self.start_time * sr)))
        end_sample = max(start_sample, int(round(self.end_time * sr)))
        return start_sample, end_sample


def normalize_amplitude(
    audio: np.ndarray,
    target_peak: float = 1.0,
    silence_eps: float = 1e-8,
) -> np.ndarray:
    """Peak-normalize waveform to [-target_peak, target_peak] while keeping silence at 0."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        raise AudioLoadError("Audio contains NaN or Inf sample values.")
    peak = float(np.max(np.abs(arr)))
    if peak <= silence_eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / peak * float(target_peak)).astype(np.float32)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel audio array into a 1D float32 mono array."""
    arr = np.asarray(audio)
    if arr.ndim == 1:
        return arr.astype(np.float32)
    if arr.ndim == 2:
        # Handle both (samples, channels) from soundfile/scipy and (channels, samples) from librosa
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return np.mean(arr, axis=0, dtype=np.float32)
        return np.mean(arr, axis=1, dtype=np.float32)
    raise AudioLoadError(f"Unsupported audio array shape: {arr.shape}")


def _resample_1d(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D mono audio while preserving exact timeline duration."""
    if orig_sr <= 0 or target_sr <= 0:
        raise AudioLoadError(f"Invalid sample rates: orig_sr={orig_sr}, target_sr={target_sr}")
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    if HAS_LIBROSA:
        return librosa.resample(
            audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr
        ).astype(np.float32)
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return scipy_signal.resample_poly(audio.astype(np.float32), up=up, down=down).astype(
        np.float32
    )


def _decode_wav_with_scipy(path: Path) -> Tuple[np.ndarray, int]:
    """Decode WAV file into float32 array in [-1, 1] and sample rate via scipy."""
    sr, data = scipy_wavfile.read(str(path))
    if data.size == 0:
        raise AudioLoadError("WAV file contains zero audio samples.")
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            arr = (data.astype(np.float32) - 128.0) / 128.0
        else:
            max_val = float(np.iinfo(data.dtype).max)
            arr = data.astype(np.float32) / max_val
    elif np.issubdtype(data.dtype, np.floating):
        arr = data.astype(np.float32)
    else:
        raise AudioLoadError(f"Unsupported WAV sample dtype: {data.dtype}")
    return _to_mono(arr), int(sr)


def _decode_with_ffmpeg(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    """Fallback decoder using ffmpeg CLI (supports MP3/WAV)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            str(tmp_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size == 0:
            raise AudioLoadError(
                f"Failed to decode audio file '{path.name}': {res.stderr.strip() or 'corrupt or unsupported audio'}"
            )
        return _decode_wav_with_scipy(tmp_wav)
    except FileNotFoundError as exc:
        raise AudioLoadError(
            f"Cannot decode '{path.name}': neither librosa/soundfile nor ffmpeg could decode it."
        ) from exc
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


def load_audio_mono_16k(
    source: Union[str, Path, bytes, BinaryIO],
    filename_hint: Optional[str] = None,
    target_sr: int = TARGET_SAMPLE_RATE,
    normalize: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load WAV or MP3 audio, convert to mono at 16 kHz, normalize amplitudes,
    and preserve original timeline.

    Returns:
        Tuple of (mono_float32_audio, sample_rate)
    """
    temp_path: Optional[Path] = None
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists() or not path.is_file():
                raise AudioLoadError(f"Audio file not found: {path}")
            ext = path.suffix.lower()
            if ext not in SUPPORTED_AUDIO_EXTENSIONS:
                raise AudioLoadError(
                    f"Unsupported file format '{ext or 'unknown'}'. Please upload a WAV or MP3 file."
                )
            if path.stat().st_size == 0:
                raise AudioLoadError(f"Audio file '{path.name}' is empty (0 bytes).")
        else:
            raw_bytes: bytes
            inferred_name = filename_hint or getattr(source, "name", "upload.wav")
            ext = Path(str(inferred_name)).suffix.lower() or ".wav"
            if ext not in SUPPORTED_AUDIO_EXTENSIONS:
                raise AudioLoadError(
                    f"Unsupported file format '{ext}'. Please upload a WAV or MP3 file."
                )
            if isinstance(source, bytes):
                raw_bytes = source
            elif hasattr(source, "getvalue"):
                raw_bytes = source.getvalue()  # type: ignore[union-attr]
            elif hasattr(source, "read"):
                pos = source.tell() if hasattr(source, "tell") else None
                raw_bytes = source.read()
                if pos is not None and hasattr(source, "seek"):
                    source.seek(pos)
            else:
                raise AudioLoadError("Invalid audio input source type.")

            if not raw_bytes:
                raise AudioLoadError("Uploaded audio file is empty (0 bytes).")

            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(raw_bytes)
                temp_path = Path(tmp.name)
            path = temp_path

        audio: Optional[np.ndarray] = None
        sr: int = target_sr

        # Attempt 1: soundfile (fast, exact for WAV and MP3 on libsndfile >= 1.1)
        if HAS_SOUNDFILE:
            try:
                data, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
                mono = _to_mono(data)
                audio = _resample_1d(mono, int(orig_sr), target_sr)
                sr = target_sr
            except Exception:
                audio = None

        # Attempt 2: librosa (supports WAV & MP3 via audioread/soundfile)
        if audio is None and HAS_LIBROSA:
            try:
                loaded, loaded_sr = librosa.load(str(path), sr=target_sr, mono=True)
                audio = np.asarray(loaded, dtype=np.float32)
                sr = int(loaded_sr)
            except Exception:
                audio = None

        # Attempt 3: scipy wavfile for .wav, or ffmpeg CLI for .mp3/.wav
        if audio is None:
            if path.suffix.lower() == ".wav":
                try:
                    mono, orig_sr = _decode_wav_with_scipy(path)
                    audio = _resample_1d(mono, orig_sr, target_sr)
                    sr = target_sr
                except Exception as exc:
                    raise AudioLoadError(
                        f"Invalid or corrupted WAV file '{path.name}': {exc}"
                    ) from exc
            else:
                mono, orig_sr = _decode_with_ffmpeg(path, target_sr)
                audio = _resample_1d(mono, orig_sr, target_sr)
                sr = target_sr

        if audio is None or audio.size == 0:
            raise AudioLoadError("Audio file contains zero samples.")

        if not np.all(np.isfinite(audio)):
            raise AudioLoadError("Decoded audio contains invalid NaN/Inf values.")

        if normalize:
            audio = normalize_amplitude(audio)

        return audio.astype(np.float32), sr
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def save_wav_16k(
    audio: np.ndarray,
    output_path: Union[str, Path],
    sr: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Save 1D float32 audio array as a 16-bit PCM mono WAV file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(_to_mono(audio), -1.0, 1.0)
    if HAS_SOUNDFILE:
        sf.write(str(out), arr, sr, subtype="PCM_16")
    else:
        pcm16 = (arr * 32767.0).astype(np.int16)
        scipy_wavfile.write(str(out), sr, pcm16)
    return out


# ---------------------------------------------------------------------------
# Short-Frame Acoustic Features (RMS Energy, Log Spectrogram, MFCC)
# ---------------------------------------------------------------------------


def compute_frame_rms(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    frame_duration_ms: float = 25.0,
    hop_duration_ms: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute short-time RMS energy per frame and frame center timestamps (seconds)."""
    arr = np.asarray(audio, dtype=np.float32)
    frame_len = max(1, int(round(sr * frame_duration_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_duration_ms / 1000.0)))

    if arr.size == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    if arr.size < frame_len:
        rms_val = float(np.sqrt(np.mean(arr**2)))
        center_t = arr.size / (2.0 * sr)
        return (
            np.array([rms_val], dtype=np.float32),
            np.array([center_t], dtype=np.float32),
        )

    # Pad tail slightly if needed so final samples are covered
    remainder = (arr.size - frame_len) % hop_len
    if remainder != 0:
        pad_width = hop_len - remainder
        padded = np.pad(arr, (0, pad_width), mode="constant")
    else:
        padded = arr

    num_frames = 1 + (padded.size - frame_len) // hop_len
    shape = (num_frames, frame_len)
    strides = (padded.strides[0] * hop_len, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12).astype(np.float32)
    total_dur = arr.size / float(sr)
    frame_starts = np.arange(num_frames, dtype=np.float32) * (hop_len / float(sr))
    frame_centers = np.minimum(total_dur, frame_starts + (frame_len / (2.0 * sr)))
    return rms, frame_centers


def compute_log_spectrogram(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute log-power spectrogram in dB along with frequency (Hz) and time (s) axes."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return (
            np.zeros((n_fft // 2 + 1, 1), dtype=np.float32),
            np.linspace(0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        )

    if HAS_LIBROSA:
        stft_mat = librosa.stft(
            arr, n_fft=n_fft, hop_length=hop_length, win_length=win_length
        )
        mag = np.abs(stft_mat)
        ref_val = float(np.max(mag)) if float(np.max(mag)) > 1e-10 else 1.0
        spec_db = librosa.amplitude_to_db(mag, ref=ref_val).astype(np.float32)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft).astype(np.float32)
        times = librosa.frames_to_time(
            np.arange(spec_db.shape[1]), sr=sr, hop_length=hop_length
        ).astype(np.float32)
        return spec_db, freqs, times

    eff_win = min(win_length, max(16, arr.size))
    eff_hop = min(hop_length, max(1, eff_win // 2))
    noverlap = max(0, eff_win - eff_hop)
    freqs, times, zxx = scipy_signal.stft(
        arr,
        fs=sr,
        window="hann",
        nperseg=eff_win,
        noverlap=noverlap,
        nfft=max(n_fft, eff_win),
    )
    mag = np.abs(zxx)
    ref_val = max(float(np.max(mag)), 1e-10)
    spec_db = (20.0 * np.log10(np.maximum(mag, 1e-10) / ref_val)).astype(np.float32)
    spec_db = np.maximum(spec_db, -80.0)
    return spec_db, freqs.astype(np.float32), times.astype(np.float32)


def _hz_to_mel(hz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int, n_fft: int, n_mels: int = 40, fmin: float = 0.0, fmax: Optional[float] = None
) -> np.ndarray:
    """Create triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    fmax_val = float(fmax) if fmax is not None else sr / 2.0
    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax_val), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        left_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        right_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))
    return fb


def compute_mfcc(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = 13,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    n_mels: int = 40,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute MFCC matrix of shape (n_mfcc, num_frames) and frame timestamps (seconds)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((n_mfcc, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)

    if HAS_LIBROSA:
        mfccs = librosa.feature.mfcc(
            y=arr,
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
        ).astype(np.float32)
        times = librosa.frames_to_time(
            np.arange(mfccs.shape[1]), sr=sr, hop_length=hop_length
        ).astype(np.float32)
        return mfccs, times

    eff_win = min(win_length, max(16, arr.size))
    eff_hop = min(hop_length, max(1, eff_win // 2))
    eff_nfft = max(n_fft, eff_win)
    _, times, zxx = scipy_signal.stft(
        arr,
        fs=sr,
        window="hann",
        nperseg=eff_win,
        noverlap=max(0, eff_win - eff_hop),
        nfft=eff_nfft,
    )
    power_spec = (np.abs(zxx) ** 2).astype(np.float32)
    mel_fb = _build_mel_filterbank(sr=sr, n_fft=eff_nfft, n_mels=n_mels)
    mel_power = np.dot(mel_fb, power_spec)
    log_mel = np.log(np.maximum(mel_power, 1e-10))
    mfccs = scipy_fft.dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc].astype(
        np.float32
    )
    return mfccs, times.astype(np.float32)


# ---------------------------------------------------------------------------
# Energy-Based Voice Activity Detection (VAD)
# ---------------------------------------------------------------------------


def detect_speech_vad(
    audio: np.ndarray,
    config: Optional[VADConfig] = None,
) -> List[SpeechChunk]:
    """Energy-based VAD using short frames and a configurable threshold.

    Steps:
      1. Compute short-frame RMS energy across the 16 kHz mono normalized waveform.
      2. Mark active frames where RMS >= config.energy_threshold.
      3. Convert contiguous active frames to [start_time, end_time] intervals on
         the original timeline.
      4. Merge nearby speech intervals separated by <= config.merge_gap_sec.
      5. Filter very short transient noise (< config.min_speech_sec).
      6. Split intervals longer than config.max_chunk_sec (30s) at local energy
         minima into chunks of at most 30 seconds while retaining exact original
         meeting start/end timestamps.
    """
    cfg = config or VADConfig()
    arr = np.asarray(audio, dtype=np.float32)
    sr = cfg.sample_rate
    total_duration = arr.size / float(sr) if sr > 0 else 0.0
    if arr.size == 0 or total_duration <= 0.0:
        return []

    rms, _ = compute_frame_rms(
        arr,
        sr=sr,
        frame_duration_ms=cfg.frame_duration_ms,
        hop_duration_ms=cfg.hop_duration_ms,
    )
    if rms.size == 0:
        return []

    active = rms >= float(cfg.energy_threshold)
    if not np.any(active):
        return []

    hop_sec = cfg.hop_duration_ms / 1000.0
    frame_sec = cfg.frame_duration_ms / 1000.0

    # 1. Extract raw active intervals
    raw_intervals: List[Tuple[float, float]] = []
    in_speech = False
    seg_start = 0.0

    for idx, is_active in enumerate(active):
        if is_active and not in_speech:
            in_speech = True
            seg_start = idx * hop_sec
        elif not is_active and in_speech:
            in_speech = False
            seg_end = min(total_duration, (idx - 1) * hop_sec + frame_sec)
            raw_intervals.append((seg_start, seg_end))
    if in_speech:
        seg_end = min(total_duration, (len(active) - 1) * hop_sec + frame_sec)
        raw_intervals.append((seg_start, seg_end))

    if not raw_intervals:
        return []

    # 2. Merge nearby speech intervals
    merged: List[Tuple[float, float]] = [raw_intervals[0]]
    for start, end in raw_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= cfg.merge_gap_sec:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    # 3. Filter intervals shorter than min_speech_sec
    filtered = [
        (s, e) for s, e in merged if (e - s) >= cfg.min_speech_sec
    ]
    if not filtered:
        return []

    # 4. Split long intervals into chunks <= max_chunk_sec (30s)
    max_len = min(float(cfg.max_chunk_sec), MAX_CLIP_DURATION_SEC)
    overlap = max(0.0, min(float(cfg.chunk_overlap_sec), max_len * 0.1))
    search_win = max(0.5, min(float(cfg.split_search_window_sec), max_len * 0.5))

    final_chunks: List[SpeechChunk] = []
    chunk_idx = 0

    for interval_start, interval_end in filtered:
        cur_start = interval_start
        while (interval_end - cur_start) > max_len + 1e-6:
            hard_limit = cur_start + max_len
            search_start = max(cur_start + max_len * 0.5, hard_limit - search_win)

            # Find minimum-energy frame inside [search_start, hard_limit]
            f_start = max(0, int(np.floor(search_start / hop_sec)))
            f_end = min(len(rms), int(np.ceil(hard_limit / hop_sec)))
            if f_end > f_start + 1:
                min_rel = int(np.argmin(rms[f_start:f_end]))
                split_time = (f_start + min_rel) * hop_sec + (frame_sec * 0.5)
                split_time = float(np.clip(split_time, search_start, hard_limit))
            else:
                split_time = hard_limit

            final_chunks.append(
                SpeechChunk(
                    chunk_index=chunk_idx,
                    start_time=round(cur_start, 3),
                    end_time=round(split_time, 3),
                )
            )
            chunk_idx += 1

            next_start = max(cur_start + 0.5, split_time - overlap)
            if next_start <= cur_start:
                next_start = split_time
            cur_start = next_start

        if interval_end - cur_start >= max(0.05, cfg.min_speech_sec * 0.5):
            # Clamp strictly to max_len in case rounding nudged by 1ms
            clamped_end = min(interval_end, cur_start + max_len)
            final_chunks.append(
                SpeechChunk(
                    chunk_index=chunk_idx,
                    start_time=round(cur_start, 3),
                    end_time=round(clamped_end, 3),
                )
            )
            chunk_idx += 1

    return final_chunks


# ---------------------------------------------------------------------------
# Visualization Helpers (Waveform, Spectrogram, MFCC)
# ---------------------------------------------------------------------------


def plot_waveform(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    vad_chunks: Optional[Sequence[SpeechChunk]] = None,
    figsize: Tuple[float, float] = (10, 2.8),
) -> plt.Figure:
    """Create a waveform plot over the original timeline with optional VAD shading."""
    arr = np.asarray(audio, dtype=np.float32)
    fig, ax = plt.subplots(figsize=figsize)
    if arr.size > 0:
        # Downsample strictly for plotting speed on multi-minute meeting recordings
        max_points = 25000
        step = max(1, arr.size // max_points)
        times = np.arange(0, arr.size, step, dtype=np.float32) / float(sr)
        ax.plot(times, arr[::step], color="#2563eb", linewidth=0.7, label="Waveform")
        if vad_chunks:
            for i, ch in enumerate(vad_chunks):
                ax.axvspan(
                    ch.start_time,
                    ch.end_time,
                    color="#22c55e",
                    alpha=0.18,
                    label="VAD Speech" if i == 0 else None,
                )
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(0.0, arr.size / float(sr))
    ax.set_ylim(-1.08, 1.08)
    ax.set_title("Normalized Mono Waveform (16 kHz)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=9)
    ax.set_ylabel("Amplitude", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_spectrogram(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    figsize: Tuple[float, float] = (10, 3.2),
) -> plt.Figure:
    """Create a log-power spectrogram plot (dB) over the original timeline."""
    spec_db, freqs, times = compute_log_spectrogram(audio, sr=sr)
    fig, ax = plt.subplots(figsize=figsize)
    t_max = float(times[-1]) if times.size > 0 else 1.0
    f_max = float(freqs[-1]) if freqs.size > 0 else sr / 2.0
    im = ax.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(t_max, 0.01), 0.0, f_max],
        cmap="magma",
        vmin=-80.0,
        vmax=0.0,
    )
    fig.colorbar(im, ax=ax, format="%+2.0f dB", pad=0.015)
    ax.set_title("Log-Power Spectrogram (dB)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=9)
    ax.set_ylabel("Frequency (Hz)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_mfcc(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = 13,
    figsize: Tuple[float, float] = (10, 3.0),
) -> plt.Figure:
    """Create an MFCC heatmap plot over the original timeline."""
    mfccs, times = compute_mfcc(audio, sr=sr, n_mfcc=n_mfcc)
    fig, ax = plt.subplots(figsize=figsize)
    t_max = float(times[-1]) if times.size > 0 else 1.0
    im = ax.imshow(
        mfccs,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(t_max, 0.01), 0.5, n_mfcc + 0.5],
        cmap="viridis",
    )
    fig.colorbar(im, ax=ax, pad=0.015)
    ax.set_yticks(range(1, n_mfcc + 1, 2))
    ax.set_title(f"MFCC Features ({n_mfcc} Coefficients)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=9)
    ax.set_ylabel("MFCC Index", fontsize=9)
    fig.tight_layout()
    return fig
