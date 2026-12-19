"""AMI Meeting Corpus download helpers, NITE XML parser (xml.etree.ElementTree),
non-overlapping <=30s speech clip extraction, and CSV/JSON manifest generation.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.audio_processing import load_audio_mono_16k, save_wav_16k
from src.config import (
    ALL_MEETINGS,
    AMI_ANNOTATIONS_ZIP_URL,
    AMI_HEADSET_AUDIO_BASE_URL,
    AMI_HF_MIRROR_URL_TEMPLATE,
    AMI_MIRROR_FALLBACK_URL_TEMPLATE,
    DEFAULT_SPEAKER_CODES,
    MAX_CLIP_DURATION_SEC,
    SPLIT_TO_MEETINGS,
    TARGET_SAMPLE_RATE,
    export_splits_json,
    get_split_for_meeting,
)

NITE_NS = "{http://nite.sourceforge.net/}"
HREF_ID_PATTERN = re.compile(r"id\(([^)]+)\)")
ALNUM_PATTERN = re.compile(r"[A-Za-z0-9]")


@dataclass
class WordToken:
    """Single word or punctuation token parsed from AMI *.words.xml."""

    nite_id: str
    text: str
    start_time: Optional[float]
    end_time: Optional[float]
    is_punc: bool = False
    is_trunc: bool = False


@dataclass
class AMISegment:
    """Parsed speech segment from AMI *.segments.xml resolved against *.words.xml."""

    segment_id: str
    meeting_id: str
    session_id: str
    speaker: str
    start_time: float
    end_time: float
    text: str
    words: List[WordToken] = field(default_factory=list)
    is_overlapping: bool = False
    global_speaker_id: Optional[str] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def has_valid_text(self) -> bool:
        return bool(self.text and ALNUM_PATTERN.search(self.text))


@dataclass
class PreparedClipRecord:
    """Metadata record for a cut <=30s non-overlapping speech clip."""

    clip_id: str
    meeting_id: str
    session_id: str
    split: str
    speaker: str
    start_time: float
    end_time: float
    duration: float
    text: str
    audio_path: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ---------------------------------------------------------------------------
# XML Parsing Helpers (xml.etree.ElementTree)
# ---------------------------------------------------------------------------


def _local_tag(elem: ET.Element) -> str:
    """Strip XML namespace prefix from an ElementTree tag."""
    tag = elem.tag
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _get_nite_id(elem: ET.Element) -> Optional[str]:
    """Extract nite:id from an XML element regardless of namespace prefix."""
    return (
        elem.attrib.get(f"{NITE_NS}id")
        or elem.attrib.get("nite:id")
        or elem.attrib.get("id")
    )


def _parse_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except ValueError:
        return None


def parse_corpus_resources_speakers(
    annotations_dir: Path,
) -> Dict[Tuple[str, str], str]:
    """Optionally parse annotations/corpusResources/meetings.xml to map
    (meeting_id, speaker_code) -> global AMI participant ID (e.g. 'MEE006').
    """
    meetings_xml = annotations_dir / "corpusResources" / "meetings.xml"
    mapping: Dict[Tuple[str, str], str] = {}
    if not meetings_xml.exists():
        return mapping

    try:
        tree = ET.parse(meetings_xml)
        root = tree.getroot()
        for elem in root.iter():
            if _local_tag(elem) == "speaker":
                obs = elem.attrib.get("observation") or ""
                agent = elem.attrib.get("nxt_agent") or elem.attrib.get("channel") or ""
                global_name = elem.attrib.get("global_name") or ""
                if obs and agent and global_name:
                    mapping[(obs.strip(), agent.strip().upper())] = global_name.strip()
    except ET.ParseError:
        pass
    return mapping


def parse_words_xml(
    words_xml_path: Path,
) -> Tuple[List[ET.Element], Dict[str, int]]:
    """Parse an AMI *.words.xml file in document order.

    Indexing ALL child elements (not only <w>, since segment href ranges in AMI
    v1.6.2 frequently start or end on <vocalsound> or <disfmarker> elements)
    ensures exact slice resolution for id(start)..id(end) pointers.
    """
    tree = ET.parse(words_xml_path)
    root = tree.getroot()
    elements: List[ET.Element] = list(root)
    id_to_idx: Dict[str, int] = {}
    for idx, elem in enumerate(elements):
        nid = _get_nite_id(elem)
        if nid:
            id_to_idx[nid] = idx
    return elements, id_to_idx


def resolve_href_elements(
    href: str,
    elements: Sequence[ET.Element],
    id_to_idx: Dict[str, int],
) -> List[ET.Element]:
    """Resolve NITE child href pointer ('...#id(X)..id(Y)' or '...#id(X)')."""
    if "#" not in href:
        return []
    fragment = href.split("#", 1)[1]
    ids = HREF_ID_PATTERN.findall(fragment)
    if not ids:
        return []
    if len(ids) == 1:
        idx = id_to_idx.get(ids[0])
        return [elements[idx]] if idx is not None else []

    start_idx = id_to_idx.get(ids[0])
    end_idx = id_to_idx.get(ids[-1])
    if start_idx is not None and end_idx is not None:
        lo, hi = min(start_idx, end_idx), max(start_idx, end_idx)
        return list(elements[lo : hi + 1])

    # Graceful fallback if one endpoint ID was missing in malformed XML
    resolved: List[ET.Element] = []
    for single_id in ids:
        idx = id_to_idx.get(single_id)
        if idx is not None:
            resolved.append(elements[idx])
    return resolved


def assemble_tokens_text(tokens: Sequence[WordToken]) -> str:
    """Format a sequence of WordTokens into clean human-readable transcript text."""
    pieces: List[str] = []
    for tok in tokens:
        txt = tok.text.strip()
        if not txt:
            continue
        if tok.is_punc:
            if pieces:
                pieces[-1] = f"{pieces[-1]}{txt}"
        else:
            pieces.append(txt)
    joined = " ".join(pieces)
    return re.sub(r"\s+", " ", joined).strip()


def parse_speaker_segments(
    meeting_id: str,
    speaker: str,
    segments_xml_path: Path,
    words_xml_path: Path,
    global_speaker_id: Optional[str] = None,
) -> List[AMISegment]:
    """Parse all segments for a single speaker (e.g. ES2002a, speaker A)."""
    if not segments_xml_path.exists() or not words_xml_path.exists():
        return []

    elements, id_to_idx = parse_words_xml(words_xml_path)
    seg_tree = ET.parse(segments_xml_path)
    seg_root = seg_tree.getroot()
    session_id = meeting_id[:-1] if meeting_id[-1].islower() else meeting_id

    parsed_segments: List[AMISegment] = []

    for seg_elem in seg_root:
        if _local_tag(seg_elem) != "segment":
            continue

        seg_id = _get_nite_id(seg_elem) or f"{meeting_id}.{speaker}.seg{len(parsed_segments)}"
        seg_start = _parse_float(
            seg_elem.attrib.get("transcriber_start") or seg_elem.attrib.get("starttime")
        )
        seg_end = _parse_float(
            seg_elem.attrib.get("transcriber_end") or seg_elem.attrib.get("endtime")
        )

        referenced_elems: List[ET.Element] = []
        for child in seg_elem:
            if _local_tag(child) == "child":
                href = child.attrib.get("href", "")
                referenced_elems.extend(resolve_href_elements(href, elements, id_to_idx))

        word_tokens: List[WordToken] = []
        for elem in referenced_elems:
            if _local_tag(elem) != "w":
                continue
            raw_text = "".join(elem.itertext()).strip()
            if not raw_text:
                continue
            is_punc = elem.attrib.get("punc", "false").lower() == "true"
            is_trunc = elem.attrib.get("trunc", "false").lower() == "true"
            w_start = _parse_float(elem.attrib.get("starttime"))
            w_end = _parse_float(elem.attrib.get("endtime"))
            word_tokens.append(
                WordToken(
                    nite_id=_get_nite_id(elem) or "",
                    text=raw_text,
                    start_time=w_start,
                    end_time=w_end,
                    is_punc=is_punc,
                    is_trunc=is_trunc,
                )
            )

        # Fall back to word boundaries if segment start/end were omitted
        if seg_start is None:
            valid_starts = [w.start_time for w in word_tokens if w.start_time is not None]
            seg_start = min(valid_starts) if valid_starts else None
        if seg_end is None:
            valid_ends = [w.end_time for w in word_tokens if w.end_time is not None]
            seg_end = max(valid_ends) if valid_ends else None

        if seg_start is None or seg_end is None or seg_end <= seg_start or seg_start < 0.0:
            continue

        text = assemble_tokens_text(word_tokens)
        parsed_segments.append(
            AMISegment(
                segment_id=seg_id,
                meeting_id=meeting_id,
                session_id=session_id,
                speaker=speaker,
                start_time=round(seg_start, 3),
                end_time=round(seg_end, 3),
                text=text,
                words=word_tokens,
                is_overlapping=False,
                global_speaker_id=global_speaker_id,
            )
        )

    return parsed_segments


def discover_meeting_speakers(meeting_id: str, annotations_dir: Path) -> List[str]:
    """Discover speaker codes (typically A, B, C, D) present for a meeting."""
    words_dir = annotations_dir / "words"
    segments_dir = annotations_dir / "segments"
    found: List[str] = []

    if words_dir.exists():
        for p in sorted(words_dir.glob(f"{meeting_id}.*.words.xml")):
            parts = p.name.split(".")
            if len(parts) >= 4:
                spk = parts[1]
                if (segments_dir / f"{meeting_id}.{spk}.segments.xml").exists():
                    found.append(spk)

    if not found:
        for spk in DEFAULT_SPEAKER_CODES:
            if (
                (words_dir / f"{meeting_id}.{spk}.words.xml").exists()
                and (segments_dir / f"{meeting_id}.{spk}.segments.xml").exists()
            ):
                found.append(spk)
    return sorted(set(found))


def flag_overlapping_segments(
    segments: Sequence[AMISegment],
    overlap_tolerance_sec: float = 0.0,
) -> List[AMISegment]:
    """Sort meeting segments chronologically and flag any overlapping intervals.

    Two segments i and j overlap if:
        min(end_i, end_j) - max(start_i, start_j) > overlap_tolerance_sec
    """
    ordered = sorted(segments, key=lambda s: (s.start_time, s.end_time, s.speaker))
    n = len(ordered)
    for i in range(n):
        seg_i = ordered[i]
        for j in range(i + 1, n):
            seg_j = ordered[j]
            if seg_j.start_time >= seg_i.end_time - overlap_tolerance_sec:
                break
            overlap = min(seg_i.end_time, seg_j.end_time) - max(
                seg_i.start_time, seg_j.start_time
            )
            if overlap > overlap_tolerance_sec:
                seg_i.is_overlapping = True
                seg_j.is_overlapping = True
    return ordered


def parse_meeting_annotations(
    meeting_id: str,
    annotations_dir: Path,
    overlap_tolerance_sec: float = 0.0,
) -> List[AMISegment]:
    """Parse all speaker segments for an AMI meeting and mark overlapping speech."""
    speakers = discover_meeting_speakers(meeting_id, annotations_dir)
    speaker_map = parse_corpus_resources_speakers(annotations_dir)
    words_dir = annotations_dir / "words"
    segments_dir = annotations_dir / "segments"

    all_segments: List[AMISegment] = []
    for spk in speakers:
        segs = parse_speaker_segments(
            meeting_id=meeting_id,
            speaker=spk,
            segments_xml_path=segments_dir / f"{meeting_id}.{spk}.segments.xml",
            words_xml_path=words_dir / f"{meeting_id}.{spk}.words.xml",
            global_speaker_id=speaker_map.get((meeting_id, spk)),
        )
        all_segments.extend(segs)

    return flag_overlapping_segments(all_segments, overlap_tolerance_sec=overlap_tolerance_sec)


def split_long_segment_by_words(
    segment: AMISegment,
    max_duration_sec: float = MAX_CLIP_DURATION_SEC,
    min_duration_sec: float = 0.25,
) -> List[AMISegment]:
    """Split a non-overlapping segment > max_duration_sec along word timestamps.

    If a segment lacks word-level timestamps to split cleanly <= max_duration_sec,
    returns an empty list so invalid/overlong un-splittable clips are excluded.
    """
    if segment.duration <= max_duration_sec:
        return [segment] if segment.duration >= min_duration_sec else []

    timed_words = [
        w for w in segment.words if (w.start_time is not None and w.end_time is not None)
    ]
    if not timed_words:
        return []

    sub_segments: List[AMISegment] = []
    current_words: List[WordToken] = []
    chunk_start: Optional[float] = None
    chunk_end: Optional[float] = None

    for tok in segment.words:
        t_start = tok.start_time if tok.start_time is not None else chunk_end
        t_end = tok.end_time if tok.end_time is not None else t_start

        if chunk_start is None:
            if t_start is None:
                continue
            chunk_start = t_start
            chunk_end = t_end if t_end is not None else t_start

        proposed_end = t_end if t_end is not None else chunk_end
        assert proposed_end is not None and chunk_start is not None

        if (proposed_end - chunk_start) > max_duration_sec and current_words:
            sub_text = assemble_tokens_text(current_words)
            assert chunk_end is not None
            dur = chunk_end - chunk_start
            if sub_text and ALNUM_PATTERN.search(sub_text) and min_duration_sec <= dur <= max_duration_sec:
                sub_segments.append(
                    AMISegment(
                        segment_id=f"{segment.segment_id}_part{len(sub_segments)}",
                        meeting_id=segment.meeting_id,
                        session_id=segment.session_id,
                        speaker=segment.speaker,
                        start_time=round(chunk_start, 3),
                        end_time=round(chunk_end, 3),
                        text=sub_text,
                        words=list(current_words),
                        is_overlapping=segment.is_overlapping,
                        global_speaker_id=segment.global_speaker_id,
                    )
                )
            current_words = [tok]
            chunk_start = t_start
            chunk_end = proposed_end
        else:
            current_words.append(tok)
            chunk_end = max(chunk_end or proposed_end, proposed_end)

    if current_words and chunk_start is not None and chunk_end is not None:
        sub_text = assemble_tokens_text(current_words)
        dur = chunk_end - chunk_start
        if sub_text and ALNUM_PATTERN.search(sub_text) and min_duration_sec <= dur <= max_duration_sec:
            sub_segments.append(
                AMISegment(
                    segment_id=f"{segment.segment_id}_part{len(sub_segments)}",
                    meeting_id=segment.meeting_id,
                    session_id=segment.session_id,
                    speaker=segment.speaker,
                    start_time=round(chunk_start, 3),
                    end_time=round(chunk_end, 3),
                    text=sub_text,
                    words=list(current_words),
                    is_overlapping=segment.is_overlapping,
                    global_speaker_id=segment.global_speaker_id,
                )
            )

    return sub_segments


def filter_finetuning_segments(
    segments: Sequence[AMISegment],
    max_duration_sec: float = MAX_CLIP_DURATION_SEC,
    min_duration_sec: float = 0.25,
    exclude_truncated: bool = True,
) -> List[AMISegment]:
    """Filter non-overlapping, valid-text segments and enforce <= 30s duration."""
    clean: List[AMISegment] = []
    for seg in segments:
        if seg.is_overlapping:
            continue
        if not seg.has_valid_text:
            continue
        if exclude_truncated and any(w.is_trunc for w in seg.words):
            continue
        if seg.duration < min_duration_sec:
            continue

        if seg.duration > max_duration_sec:
            clean.extend(
                split_long_segment_by_words(
                    seg,
                    max_duration_sec=max_duration_sec,
                    min_duration_sec=min_duration_sec,
                )
            )
        else:
            clean.append(seg)
    return clean


# ---------------------------------------------------------------------------
# Audio Clip Cutting & CSV/JSON Manifest Export
# ---------------------------------------------------------------------------


def cut_clips_for_meeting(
    meeting_id: str,
    audio_dir: Path,
    annotations_dir: Path,
    clips_root_dir: Path,
    split: Optional[str] = None,
    max_duration_sec: float = MAX_CLIP_DURATION_SEC,
    min_duration_sec: float = 0.25,
) -> Tuple[List[PreparedClipRecord], List[AMISegment]]:
    """Parse XML annotations for one meeting, cut non-overlapping <=30s WAV clips,
    and return (prepared_clip_records, all_raw_segments).
    """
    split_name = split or get_split_for_meeting(meeting_id)
    wav_path = audio_dir / f"{meeting_id}.Mix-Headset.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"Missing meeting WAV file: {wav_path}")

    all_segments = parse_meeting_annotations(
        meeting_id=meeting_id,
        annotations_dir=annotations_dir,
    )
    valid_segments = filter_finetuning_segments(
        all_segments,
        max_duration_sec=max_duration_sec,
        min_duration_sec=min_duration_sec,
    )

    audio, sr = load_audio_mono_16k(wav_path, target_sr=TARGET_SAMPLE_RATE, normalize=True)
    total_samples = audio.size
    meeting_clips_dir = clips_root_dir / split_name / meeting_id
    meeting_clips_dir.mkdir(parents=True, exist_ok=True)

    records: List[PreparedClipRecord] = []
    for idx, seg in enumerate(valid_segments):
        s_sample = max(0, int(round(seg.start_time * sr)))
        e_sample = min(total_samples, int(round(seg.end_time * sr)))
        if e_sample <= s_sample:
            continue
        actual_dur = (e_sample - s_sample) / float(sr)
        if actual_dur < min_duration_sec or actual_dur > max_duration_sec + 1e-3:
            continue

        clip_id = f"{meeting_id}_{seg.speaker}_{idx:04d}"
        clip_wav_path = meeting_clips_dir / f"{clip_id}.wav"
        save_wav_16k(audio[s_sample:e_sample], clip_wav_path, sr=sr)

        records.append(
            PreparedClipRecord(
                clip_id=clip_id,
                meeting_id=meeting_id,
                session_id=seg.session_id,
                split=split_name,
                speaker=seg.speaker,
                start_time=round(seg.start_time, 3),
                end_time=round(min(seg.end_time, total_samples / float(sr)), 3),
                duration=round(actual_dur, 3),
                text=seg.text,
                audio_path=str(clip_wav_path),
            )
        )

    return records, all_segments


def write_manifest_csv_and_json(
    records: Sequence[PreparedClipRecord],
    csv_path: Path,
    json_path: Path,
) -> None:
    """Save clip records to both CSV and JSON files."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "clip_id",
        "meeting_id",
        "session_id",
        "split",
        "speaker",
        "start_time",
        "end_time",
        "duration",
        "text",
        "audio_path",
    ]
    rows = [r.to_dict() for r in records]

    with csv_path.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def load_manifest_records(manifest_path: Path) -> List[PreparedClipRecord]:
    """Load PreparedClipRecords from either a JSON or CSV manifest file."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    if manifest_path.suffix.lower() == ".json":
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [PreparedClipRecord(**item) for item in raw]

    records: List[PreparedClipRecord] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        for row in reader:
            records.append(
                PreparedClipRecord(
                    clip_id=row["clip_id"],
                    meeting_id=row["meeting_id"],
                    session_id=row["session_id"],
                    split=row["split"],
                    speaker=row["speaker"],
                    start_time=float(row["start_time"]),
                    end_time=float(row["end_time"]),
                    duration=float(row["duration"]),
                    text=row["text"],
                    audio_path=row["audio_path"],
                )
            )
    return records


def prepare_ami_dataset(
    audio_dir: Path,
    annotations_dir: Path,
    clips_dir: Path,
    manifests_dir: Path,
    splits: Iterable[str] = ("train", "validation", "test"),
    skip_missing_meetings: bool = False,
    reuse_existing: bool = True,
) -> Dict[str, List[PreparedClipRecord]]:
    """Prepare paired audio clips and CSV/JSON manifests across fixed AMI splits.

    Note:
      - Training (44) & Validation (8) non-overlapping <=30s clips are used for
        Whisper fine-tuning and checkpoint selection.
      - Test (8) annotations are NEVER passed as model input; reference segments
        (including overlap flags) are exported to reference_segments_test.json
        strictly for final WER and speaker turn evaluation.
      - When `reuse_existing` is True (default), already-prepared manifests and
        clip WAVs (e.g. persisted on Google Drive) are reused without re-cutting.
    """
    manifests_dir.mkdir(parents=True, exist_ok=True)
    export_splits_json(manifests_dir / "splits.json")

    results: Dict[str, List[PreparedClipRecord]] = {}

    for split_name in splits:
        if split_name not in SPLIT_TO_MEETINGS:
            raise ValueError(f"Unknown split '{split_name}'. Expected train/validation/test.")

        ref_path = manifests_dir / f"reference_segments_{split_name}.json"
        if reuse_existing and split_name == "test" and ref_path.exists():
            print(f"[Reused] Existing test reference annotations at '{ref_path}'.")
            results[split_name] = []
            continue

        json_manifest = manifests_dir / f"{split_name}_manifest.json"
        if reuse_existing and split_name != "test" and json_manifest.exists():
            cached_recs = load_manifest_records(json_manifest)
            if cached_recs and all(Path(r.audio_path).exists() for r in cached_recs):
                print(
                    f"[Reused] Existing '{split_name}' manifest & {len(cached_recs)} clips "
                    f"from '{json_manifest}'."
                )
                results[split_name] = cached_recs
                continue

        split_records: List[PreparedClipRecord] = []
        reference_segments_dump: Dict[str, List[Dict[str, object]]] = {}

        for meeting_id in SPLIT_TO_MEETINGS[split_name]:
            wav_path = audio_dir / f"{meeting_id}.Mix-Headset.wav"
            if not wav_path.exists():
                if skip_missing_meetings:
                    continue
                raise FileNotFoundError(
                    f"Required AMI recording not found: {wav_path}. "
                    f"Download all 60 ES Mix-Headset WAVs into {audio_dir}."
                )

            if split_name == "test":
                # Keep test meetings untouched for fine-tuning; export reference
                # annotations strictly for test-time evaluation.
                raw_segs = parse_meeting_annotations(
                    meeting_id=meeting_id,
                    annotations_dir=annotations_dir,
                )
                reference_segments_dump[meeting_id] = [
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
                    for s in raw_segs
                ]
            else:
                recs, raw_segs = cut_clips_for_meeting(
                    meeting_id=meeting_id,
                    audio_dir=audio_dir,
                    annotations_dir=annotations_dir,
                    clips_root_dir=clips_dir,
                    split=split_name,
                )
                split_records.extend(recs)
                reference_segments_dump[meeting_id] = [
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
                    for s in raw_segs
                ]

        if split_name != "test":
            write_manifest_csv_and_json(
                split_records,
                csv_path=manifests_dir / f"{split_name}_manifest.csv",
                json_path=manifests_dir / f"{split_name}_manifest.json",
            )

        ref_path = manifests_dir / f"reference_segments_{split_name}.json"
        ref_path.write_text(
            json.dumps(reference_segments_dump, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        results[split_name] = split_records

    return results


# ---------------------------------------------------------------------------
# AMI Download Helpers (invoked ONLY explicitly on Colab / CLI)
# ---------------------------------------------------------------------------


def download_file_with_fallback(
    urls: Sequence[str],
    dest_path: Path,
    unavailable_hosts: Optional[set[str]] = None,
) -> Path:
    """Download a file trying primary URL first, then fallback URLs."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    last_err: Optional[Exception] = None
    tmp_dest = dest_path.with_suffix(dest_path.suffix + ".part")
    candidates = [
        u
        for u in urls
        if unavailable_hosts is None
        or urllib.parse.urlparse(u).netloc not in unavailable_hosts
    ] or list(urls)
    for idx, url in enumerate(candidates):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MeetingAI/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_dest.open("wb") as out:
                shutil.copyfileobj(resp, out)
            tmp_dest.replace(dest_path)
            return dest_path
        except (urllib.error.URLError, OSError) as err:
            last_err = err
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            if (
                unavailable_hosts is not None
                and isinstance(err, urllib.error.HTTPError)
                and err.code in (502, 503, 504)
            ):
                unavailable_hosts.add(urllib.parse.urlparse(url).netloc)
            if idx < len(candidates) - 1:
                print(f"  Mirror {urllib.parse.urlparse(url).netloc} failed ({err}); trying fallback...")
    raise RuntimeError(f"Failed to download {dest_path.name} from {urls}: {last_err}")


def download_ami_edinburgh_corpus(
    audio_dir: Path,
    annotations_dir: Path,
    meetings: Optional[Sequence[str]] = None,
) -> None:
    """Download AMI manual annotations v1.6.2 (words/, segments/, corpusResources/)
    and the 60 Edinburgh Scenario Mix-Headset WAVs (ES2002a..ES2016d).
    """
    target_meetings = list(meetings) if meetings is not None else ALL_MEETINGS
    audio_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download and extract manual annotations v1.6.2 once
    required_folders = ("words", "segments", "corpusResources")
    if not all((annotations_dir / folder).exists() for folder in required_folders):
        zip_path = annotations_dir / "ami_public_manual_1.6.2.zip"
        download_file_with_fallback([AMI_ANNOTATIONS_ZIP_URL], zip_path)
        extract_tmp = annotations_dir / "_extract_tmp"
        extract_tmp.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_tmp)
            for folder in required_folders:
                matches = list(extract_tmp.rglob(folder))
                if matches:
                    target_folder = annotations_dir / folder
                    if target_folder.exists():
                        shutil.rmtree(target_folder)
                    shutil.move(str(matches[0]), str(target_folder))
        finally:
            shutil.rmtree(extract_tmp, ignore_errors=True)
            zip_path.unlink(missing_ok=True)

    # 2. Download Mix-Headset WAV files
    unavailable_hosts: set[str] = set()
    for idx, meeting_id in enumerate(target_meetings, start=1):
        wav_name = f"{meeting_id}.Mix-Headset.wav"
        dest_wav = audio_dir / wav_name
        if dest_wav.exists() and dest_wav.stat().st_size > 0:
            print(f"[{idx}/{len(target_meetings)}] Skipping existing {wav_name}")
            continue
        primary_url = f"{AMI_HEADSET_AUDIO_BASE_URL.rstrip('/')}/{wav_name}"
        fallback_url = AMI_MIRROR_FALLBACK_URL_TEMPLATE.format(meeting_id=meeting_id)
        hf_mirror_url = AMI_HF_MIRROR_URL_TEMPLATE.format(meeting_id=meeting_id)
        print(f"[{idx}/{len(target_meetings)}] Downloading {wav_name} ...")
        download_file_with_fallback(
            [primary_url, fallback_url, hf_mirror_url],
            dest_wav,
            unavailable_hosts=unavailable_hosts,
        )
