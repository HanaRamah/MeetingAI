"""Unit tests for AMI fixed splits, XML ElementTree parsing, overlap exclusion,
word-boundary >30s clip splitting, and CSV/JSON manifest generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from src.config import (
    ALL_MEETINGS,
    TEST_MEETINGS,
    TRAIN_MEETINGS,
    VAL_MEETINGS,
    export_splits_json,
    get_split_for_meeting,
)
from src.dataset_prep import (
    load_manifest_records,
    parse_meeting_annotations,
    prepare_ami_dataset,
)


def test_official_ami_split_counts_and_disjointness(tmp_path: Path) -> None:
    assert len(TRAIN_MEETINGS) == 44
    assert len(VAL_MEETINGS) == 8
    assert len(TEST_MEETINGS) == 8
    assert len(ALL_MEETINGS) == 60

    train_set = set(TRAIN_MEETINGS)
    val_set = set(VAL_MEETINGS)
    test_set = set(TEST_MEETINGS)

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert len(train_set | val_set | test_set) == 60

    assert get_split_for_meeting("ES2002a") == "train"
    assert get_split_for_meeting("ES2003d") == "validation"
    assert get_split_for_meeting("ES2004b") == "test"
    assert get_split_for_meeting("ES2014c") == "test"

    splits_file = tmp_path / "splits.json"
    payload = export_splits_json(splits_file)
    assert splits_file.exists()
    assert payload["total_recordings"] == 60


def test_ami_xml_parsing_overlap_and_clip_cutting(
    synthetic_ami_workspace: Dict[str, Path],
) -> None:
    annotations_dir = synthetic_ami_workspace["annotations_dir"]
    audio_dir = synthetic_ami_workspace["audio_dir"]
    clips_dir = synthetic_ami_workspace["clips_dir"]
    manifests_dir = synthetic_ami_workspace["manifests_dir"]

    raw_segments = parse_meeting_annotations("ES2002a", annotations_dir)
    # 4 segments from A + 2 segments from B = 6 raw segments
    assert len(raw_segments) == 6

    # Segment starting on <vocalsound> + punctuation should assemble "Hello team."
    first_seg = raw_segments[0]
    assert first_seg.speaker == "A"
    assert first_seg.text == "Hello team."
    assert first_seg.global_speaker_id == "MEE001"
    assert not first_seg.is_overlapping

    # Overlapping segments [8.0..10.5] (A) and [9.0..10.8] (B) must be flagged
    overlapping = [s for s in raw_segments if s.is_overlapping]
    assert len(overlapping) == 2
    assert {s.speaker for s in overlapping} == {"A", "B"}

    # Vocalsound-only segment has empty lexical text -> has_valid_text == False
    laugh_seg = [s for s in raw_segments if s.start_time == 11.0][0]
    assert not laugh_seg.has_valid_text

    # Run dataset prep skipping missing meetings (only ES2002a exists in fixture)
    results = prepare_ami_dataset(
        audio_dir=audio_dir,
        annotations_dir=annotations_dir,
        clips_dir=clips_dir,
        manifests_dir=manifests_dir,
        splits=("train",),
        skip_missing_meetings=True,
    )

    train_clips = results["train"]
    # Expected clean clips:
    # 1. A [1.00..2.55] "Hello team."
    # 2. B [4.00..6.50] "Good morning"
    # 3. A [12.00..46.00] (34s > 30s) split along word timestamps into 2 clips <= 30s:
    #    [12.00..38.00] "First long" (26s) and [38.50..46.00] "discussion" (7.5s)
    # Excluded: overlapping segments & vocalsound-only segment!
    assert len(train_clips) == 4
    texts = [c.text for c in train_clips]
    assert "Hello team." in texts
    assert "Good morning" in texts
    assert "First long" in texts
    assert "discussion" in texts
    assert all(0.25 <= c.duration <= 30.0 for c in train_clips)
    assert all(Path(c.audio_path).exists() for c in train_clips)

    # Verify CSV and JSON manifest round-trip
    csv_loaded = load_manifest_records(manifests_dir / "train_manifest.csv")
    json_loaded = load_manifest_records(manifests_dir / "train_manifest.json")
    assert len(csv_loaded) == 4
    assert len(json_loaded) == 4
    assert [r.text for r in csv_loaded] == [r.text for r in json_loaded]
