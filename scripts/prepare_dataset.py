#!/usr/bin/env python3
"""Parse AMI XML annotations (xml.etree.ElementTree), cut non-overlapping <=30s
speech clips for train/validation splits, and export CSV & JSON manifests plus
official split IDs (splits.json).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ANNOTATIONS_DIR, AUDIO_DIR, CLIPS_DIR, MANIFESTS_DIR
from src.dataset_prep import prepare_ami_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare AMI speech recognition clips and CSV/JSON manifests."
    )
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--annotations-dir", type=Path, default=ANNOTATIONS_DIR)
    parser.add_argument("--clips-dir", type=Path, default=CLIPS_DIR)
    parser.add_argument("--manifests-dir", type=Path, default=MANIFESTS_DIR)
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip meetings whose WAV file has not been downloaded yet.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-cut all clips even if valid manifests & clip WAVs already exist on Drive/disk.",
    )
    args = parser.parse_args()

    results = prepare_ami_dataset(
        audio_dir=args.audio_dir,
        annotations_dir=args.annotations_dir,
        clips_dir=args.clips_dir,
        manifests_dir=args.manifests_dir,
        skip_missing_meetings=args.skip_missing,
        reuse_existing=not args.force,
    )
    print(f"Saved official split IDs to: {args.manifests_dir / 'splits.json'}")
    for split_name, recs in results.items():
        if split_name != "test":
            print(f"  [{split_name}] {len(recs)} non-overlapping <=30s clips prepared.")
        else:
            print(
                f"  [test] Reference annotations exported to "
                f"{args.manifests_dir / 'reference_segments_test.json'} (untouched for training)."
            )


if __name__ == "__main__":
    main()
