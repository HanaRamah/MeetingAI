#!/usr/bin/env python3
"""Download AMI Edinburgh Scenario Meetings (ES2002a..ES2016d, 60 WAVs) and
AMI manual annotations v1.6.2 (words/, segments/, corpusResources/).

Run this on Google Colab or a remote GPU workspace (NOT run automatically).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_MEETINGS, ANNOTATIONS_DIR, AUDIO_DIR, SPLIT_TO_MEETINGS
from src.dataset_prep import download_ami_edinburgh_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download AMI Edinburgh Scenario Mix-Headset WAVs & manual annotations v1.6.2."
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=AUDIO_DIR,
        help="Destination folder for *.Mix-Headset.wav files (default: audio/).",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=ANNOTATIONS_DIR,
        help="Destination folder for words/, segments/, corpusResources/ (default: annotations/).",
    )
    parser.add_argument(
        "--split",
        choices=["all", "train", "validation", "test"],
        default="all",
        help="Download all 60 recordings (default) or a specific split subset.",
    )
    parser.add_argument(
        "--meetings",
        nargs="*",
        default=None,
        help="Optional explicit list of meeting IDs (e.g. ES2002a ES2004a) for quick smoke checks.",
    )
    args = parser.parse_args()

    if args.meetings:
        meetings = args.meetings
    elif args.split == "all":
        meetings = ALL_MEETINGS
    else:
        meetings = SPLIT_TO_MEETINGS[args.split]

    print(
        f"Starting AMI download for {len(meetings)} meeting(s) into '{args.audio_dir}' "
        f"and annotations into '{args.annotations_dir}'..."
    )
    download_ami_edinburgh_corpus(
        audio_dir=args.audio_dir,
        annotations_dir=args.annotations_dir,
        meetings=meetings,
    )
    print("AMI download completed successfully.")


if __name__ == "__main__":
    main()
