"""Speaker diarization using frozen SpeechBrain ECAPA-TDNN embeddings
(speechbrain/spkrec-ecapa-voxceleb) on 1-2s speech windows, L2 normalization,
scikit-learn K-means clustering (2-4 speakers), and adjacent turn merging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from src.audio_processing import SpeechChunk
from src.config import DiarizationConfig, SPEAKER_EMBEDDING_MODEL, TARGET_SAMPLE_RATE

try:
    from sklearn.cluster import KMeans as SklearnKMeans  # type: ignore
    from sklearn.preprocessing import normalize as sklearn_normalize  # type: ignore

    HAS_SKLEARN = True
except ImportError:
    SklearnKMeans = None
    sklearn_normalize = None
    HAS_SKLEARN = False


@dataclass(frozen=True)
class SpeechWindow:
    """Short speech window (e.g. 1-2s) within a VAD speech interval."""

    vad_group_id: int
    start_time: float
    end_time: float

    @property
    def center_time(self) -> float:
        return 0.5 * (self.start_time + self.end_time)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass(frozen=True)
class SpeakerTurn:
    """Contiguous speaker turn with anonymous speaker label (e.g. 'Speaker 1')."""

    start_time: float
    end_time: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


class EmbeddingBackend(Protocol):
    """Protocol for frozen speaker embedding extractors."""

    def extract_embeddings(
        self,
        window_waveforms: Sequence[np.ndarray],
        sr: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        """Return array of shape (num_windows, embedding_dim)."""
        ...


class DummyEmbeddingBackend:
    """Offline acoustic descriptor backend for unit tests & zero-download GUI demos.

    Computes deterministic spectral-band energy & zero-crossing descriptors so
    synthetic test speakers with distinct frequencies separate cleanly via K-means.
    """

    def __init__(self, embedding_dim: int = 192) -> None:
        self.embedding_dim = embedding_dim

    def extract_embeddings(
        self,
        window_waveforms: Sequence[np.ndarray],
        sr: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        if not window_waveforms:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        embs = np.zeros((len(window_waveforms), self.embedding_dim), dtype=np.float32)
        for idx, wav in enumerate(window_waveforms):
            arr = np.asarray(wav, dtype=np.float32)
            if arr.size < 16:
                embs[idx, 0] = 1.0
                continue
            spec = np.abs(np.fft.rfft(arr, n=max(512, self.embedding_dim * 2)))
            bins = np.array_split(spec, self.embedding_dim)
            vec = np.array([float(np.mean(b)) for b in bins], dtype=np.float32)
            embs[idx] = vec
        return embs


class SpeechBrainECAPABackend:
    """Frozen SpeechBrain ECAPA-TDNN speaker embedding extractor
    (speechbrain/spkrec-ecapa-voxceleb).
    """

    def __init__(
        self,
        model_id: str = SPEAKER_EMBEDDING_MODEL,
        savedir: str = "checkpoints/spkrec-ecapa-voxceleb",
        device: Optional[str] = None,
    ) -> None:
        import torch

        # Compatibility shim for modern Torchaudio >= 2.5 on Google Colab
        try:
            import torchaudio  # type: ignore

            if not hasattr(torchaudio, "list_audio_backends"):
                torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
        except ImportError:
            pass

        try:
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier  # type: ignore

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        hparams_kwargs: Dict[str, object] = {
            "source": model_id,
            "savedir": savedir,
            "run_opts": {"device": self.device},
        }
        # Google Drive FUSE mounts do not support POSIX symlinks; use COPY strategy if supported
        try:
            import inspect
            from speechbrain.utils.fetching import LocalStrategy  # type: ignore

            if (
                "local_strategy"
                in inspect.signature(EncoderClassifier.from_hparams).parameters
            ):
                hparams_kwargs["local_strategy"] = LocalStrategy.COPY
        except Exception:
            pass

        self.classifier = EncoderClassifier.from_hparams(**hparams_kwargs)
        # Keep speaker model strictly frozen (Section 4)
        self.classifier.eval()
        for param in self.classifier.parameters():
            param.requires_grad = False

    def extract_embeddings(
        self,
        window_waveforms: Sequence[np.ndarray],
        sr: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        torch = self.torch
        if not window_waveforms:
            return np.zeros((0, 192), dtype=np.float32)

        min_samples = int(0.25 * sr)
        vectors: List[np.ndarray] = []
        with torch.no_grad():
            for wav in window_waveforms:
                arr = np.asarray(wav, dtype=np.float32)
                if arr.size < min_samples:
                    arr = np.pad(arr, (0, min_samples - arr.size), mode="constant")
                tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
                emb = self.classifier.encode_batch(tensor)
                vec = emb.squeeze().detach().cpu().numpy().astype(np.float32)
                vectors.append(vec.reshape(-1))
        return np.vstack(vectors).astype(np.float32)


# ---------------------------------------------------------------------------
# Windowing, Normalization, K-Means Clustering & Turn Merging
# ---------------------------------------------------------------------------


def l2_normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize row embedding vectors."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.size == 0:
        return arr
    if HAS_SKLEARN:
        return sklearn_normalize(arr, norm="l2", axis=1).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def _numpy_kmeans_fallback(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    max_iter: int = 100,
) -> np.ndarray:
    """Deterministic K-means++ fallback used ONLY if scikit-learn is missing."""
    rng = np.random.default_rng(random_state)
    n_samples = embeddings.shape[0]
    centroids = np.empty((n_clusters, embeddings.shape[1]), dtype=np.float32)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = embeddings[first_idx]

    for c in range(1, n_clusters):
        dists = np.min(
            np.sum((embeddings[:, None, :] - centroids[None, :c, :]) ** 2, axis=2),
            axis=1,
        )
        total = float(np.sum(dists))
        if total <= 1e-12:
            idx = c % n_samples
        else:
            probs = dists / total
            idx = int(rng.choice(n_samples, p=probs))
        centroids[c] = embeddings[idx]

    labels = np.zeros(n_samples, dtype=np.int32)
    for _ in range(max_iter):
        sq_dists = np.sum(
            (embeddings[:, None, :] - centroids[None, :, :]) ** 2, axis=2
        )
        new_labels = np.argmin(sq_dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            members = embeddings[labels == c]
            if len(members) > 0:
                centroids[c] = np.mean(members, axis=0)
    return labels


def cluster_speaker_embeddings(
    normalized_embeddings: np.ndarray,
    num_speakers: int,
    random_state: int = 42,
) -> np.ndarray:
    """Cluster L2-normalized embeddings into anonymous speakers using scikit-learn K-means."""
    if not (2 <= num_speakers <= 4):
        raise ValueError(
            f"Number of speakers must be between 2 and 4 (got {num_speakers})."
        )

    n_samples = normalized_embeddings.shape[0]
    if n_samples == 0:
        return np.zeros(0, dtype=np.int32)

    eff_k = min(num_speakers, n_samples)
    if eff_k <= 1:
        return np.zeros(n_samples, dtype=np.int32)

    if HAS_SKLEARN:
        kmeans = SklearnKMeans(
            n_clusters=eff_k,
            random_state=random_state,
            n_init=10,
        )
        return kmeans.fit_predict(normalized_embeddings).astype(np.int32)

    return _numpy_kmeans_fallback(
        normalized_embeddings, n_clusters=eff_k, random_state=random_state
    )


def merge_overlapping_vad_regions(
    vad_chunks: Sequence[SpeechChunk],
) -> List[Tuple[float, float]]:
    """Collapse any overlapping/contiguous VAD chunks into clean speech regions
    before sliding 1-2s diarization windows.
    """
    if not vad_chunks:
        return []
    ordered = sorted(vad_chunks, key=lambda c: (c.start_time, c.end_time))
    regions: List[Tuple[float, float]] = [(ordered[0].start_time, ordered[0].end_time)]
    for ch in ordered[1:]:
        prev_s, prev_e = regions[-1]
        if ch.start_time <= prev_e + 1e-4:
            regions[-1] = (prev_s, max(prev_e, ch.end_time))
        else:
            regions.append((ch.start_time, ch.end_time))
    return regions


def build_speech_windows(
    vad_chunks: Sequence[SpeechChunk],
    window_sec: float = 1.5,
    hop_sec: float = 0.75,
    min_window_sec: float = 0.25,
) -> List[SpeechWindow]:
    """Slice VAD speech regions into short overlapping windows (e.g. 1.5s window, 0.75s hop)."""
    regions = merge_overlapping_vad_regions(vad_chunks)
    windows: List[SpeechWindow] = []

    for group_id, (reg_start, reg_end) in enumerate(regions):
        dur = reg_end - reg_start
        if dur < min_window_sec:
            continue
        if dur <= window_sec:
            windows.append(
                SpeechWindow(
                    vad_group_id=group_id,
                    start_time=round(reg_start, 3),
                    end_time=round(reg_end, 3),
                )
            )
            continue

        cur = reg_start
        last_end = reg_start
        while cur + window_sec <= reg_end + 1e-6:
            w_end = min(reg_end, cur + window_sec)
            windows.append(
                SpeechWindow(
                    vad_group_id=group_id,
                    start_time=round(cur, 3),
                    end_time=round(w_end, 3),
                )
            )
            last_end = w_end
            cur += hop_sec

        # Cover tail remainder if meaningful speech remains
        if reg_end - last_end >= min_window_sec * 0.5:
            tail_start = max(reg_start, reg_end - window_sec)
            windows.append(
                SpeechWindow(
                    vad_group_id=group_id,
                    start_time=round(tail_start, 3),
                    end_time=round(reg_end, 3),
                )
            )

    return windows


def canonicalize_speaker_labels(raw_cluster_ids: Sequence[int]) -> List[str]:
    """Map arbitrary K-means cluster integers to chronological anonymous labels
    ('Speaker 1', 'Speaker 2', ...).
    """
    mapping: Dict[int, str] = {}
    labels: List[str] = []
    for cid in raw_cluster_ids:
        c_int = int(cid)
        if c_int not in mapping:
            mapping[c_int] = f"Speaker {len(mapping) + 1}"
        labels.append(mapping[c_int])
    return labels


def windows_to_merged_turns(
    windows: Sequence[SpeechWindow],
    speaker_labels: Sequence[str],
    merge_turn_gap_sec: float = 0.45,
) -> List[SpeakerTurn]:
    """Resolve overlapping sliding windows into non-overlapping turns and merge
    adjacent turns assigned to the same anonymous speaker.
    """
    if not windows or not speaker_labels:
        return []

    # Group windows by continuous VAD region so non-speech silences are preserved
    grouped: Dict[int, List[Tuple[SpeechWindow, str]]] = {}
    for win, spk in zip(windows, speaker_labels):
        grouped.setdefault(win.vad_group_id, []).append((win, spk))

    raw_turns: List[SpeakerTurn] = []
    for group_id in sorted(grouped.keys()):
        items = grouped[group_id]
        reg_start = items[0][0].start_time
        reg_end = items[-1][0].end_time

        if len(items) == 1:
            raw_turns.append(
                SpeakerTurn(
                    start_time=round(reg_start, 3),
                    end_time=round(reg_end, 3),
                    speaker=items[0][1],
                )
            )
            continue

        cur_start = reg_start
        cur_spk = items[0][1]
        for i in range(len(items) - 1):
            w_curr, spk_curr = items[i]
            w_next, spk_next = items[i + 1]
            if spk_next != cur_spk:
                boundary = 0.5 * (w_curr.center_time + w_next.center_time)
                boundary = float(np.clip(boundary, cur_start + 0.01, reg_end))
                raw_turns.append(
                    SpeakerTurn(
                        start_time=round(cur_start, 3),
                        end_time=round(boundary, 3),
                        speaker=cur_spk,
                    )
                )
                cur_start = boundary
                cur_spk = spk_next

        if reg_end > cur_start:
            raw_turns.append(
                SpeakerTurn(
                    start_time=round(cur_start, 3),
                    end_time=round(reg_end, 3),
                    speaker=cur_spk,
                )
            )

    if not raw_turns:
        return []

    # Merge adjacent turns with identical speaker label within merge_turn_gap_sec
    merged: List[SpeakerTurn] = [raw_turns[0]]
    for turn in raw_turns[1:]:
        prev = merged[-1]
        if (
            turn.speaker == prev.speaker
            and (turn.start_time - prev.end_time) <= merge_turn_gap_sec
        ):
            merged[-1] = SpeakerTurn(
                start_time=prev.start_time,
                end_time=max(prev.end_time, turn.end_time),
                speaker=prev.speaker,
            )
        else:
            merged.append(turn)

    return merged


class SpeakerDiarizer:
    """End-to-end speaker diarization module combining frozen ECAPA-TDNN
    embeddings on 1-2s speech windows with L2-normalized K-means clustering.
    """

    def __init__(
        self,
        config: Optional[DiarizationConfig] = None,
        backend: Optional[EmbeddingBackend] = None,
        use_dummy: bool = False,
    ) -> None:
        self.config = config or DiarizationConfig()
        if not (2 <= self.config.num_speakers <= 4):
            raise ValueError(
                f"num_speakers must be between 2 and 4 (got {self.config.num_speakers})."
            )
        if backend is not None:
            self.backend = backend
        elif use_dummy:
            self.backend = DummyEmbeddingBackend()
        else:
            self.backend = SpeechBrainECAPABackend(
                model_id=self.config.embedding_model_id,
                savedir=self.config.savedir,
            )

    def diarize(
        self,
        audio: np.ndarray,
        vad_chunks: Sequence[SpeechChunk],
        sr: int = TARGET_SAMPLE_RATE,
        num_speakers: Optional[int] = None,
    ) -> List[SpeakerTurn]:
        """Extract window embeddings, L2-normalize, cluster with K-means, and merge turns."""
        k_speakers = (
            int(num_speakers) if num_speakers is not None else self.config.num_speakers
        )
        if not (2 <= k_speakers <= 4):
            raise ValueError(
                f"num_speakers must be between 2 and 4 (got {k_speakers})."
            )

        if audio.size == 0 or not vad_chunks:
            return []

        windows = build_speech_windows(
            vad_chunks,
            window_sec=self.config.window_sec,
            hop_sec=self.config.hop_sec,
            min_window_sec=self.config.min_window_sec,
        )
        if not windows:
            return []

        waveforms: List[np.ndarray] = []
        for win in windows:
            s_idx = min(audio.size, max(0, int(round(win.start_time * sr))))
            e_idx = min(audio.size, max(s_idx, int(round(win.end_time * sr))))
            waveforms.append(audio[s_idx:e_idx])

        raw_embeddings = self.backend.extract_embeddings(waveforms, sr=sr)
        norm_embeddings = l2_normalize_embeddings(raw_embeddings)
        cluster_ids = cluster_speaker_embeddings(
            norm_embeddings,
            num_speakers=k_speakers,
            random_state=self.config.random_state,
        )
        speaker_labels = canonicalize_speaker_labels(cluster_ids)
        return windows_to_merged_turns(
            windows,
            speaker_labels,
            merge_turn_gap_sec=self.config.merge_turn_gap_sec,
        )
