#!/usr/bin/env python3
"""Run the end-to-end MeetingAI pipeline on a single WAV or MP3 recording from CLI
and export TXT & JSON transcripts (plus optional waveform/spectrogram/MFCC plots).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_processing import (
    AudioLoadError,
    plot_mfcc,
    plot_spectrogram,
    plot_waveform,
)
from src.config import ASRConfig, DEFAULT_FINETUNED_DIR, DiarizationConfig, OUTPUTS_DIR, VADConfig
from src.pipeline import MeetingAIPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MeetingAI speech recognition + speaker diarization on a WAV/MP3 file."
    )
    parser.add_argument("audio_file", type=Path, help="Input WAV or MP3 file path.")
    parser.add_argument(
        "--model-mode",
        choices=["baseline", "finetuned", "multilingual", "dummy", "dummy_multilingual"],
        default="baseline",
        help="Whisper ASR mode (default: baseline).",
    )
    parser.add_argument(
        "--finetuned-path",
        type=str,
        default=str(DEFAULT_FINETUNED_DIR),
        help="Path or Hub ID for fine-tuned Whisper checkpoint.",
    )
    parser.add_argument(
        "--speakers",
        type=int,
        choices=[2, 3, 4],
        default=4,
        help="Expected number of speakers (2-4).",
    )
    parser.add_argument(
        "--energy-threshold",
        type=float,
        default=0.025,
        help="Energy-based VAD RMS threshold (default: 0.025).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory to write exported TXT/JSON transcripts and plots.",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Also save waveform, spectrogram, and MFCC PNG figures.",
    )
    args = parser.parse_args()

    try:
        pipeline = MeetingAIPipeline(
            vad_config=VADConfig(energy_threshold=args.energy_threshold),
            asr_config=ASRConfig(
                model_mode=args.model_mode,
                finetuned_model_path=args.finetuned_path,
            ),
            diarization_config=DiarizationConfig(num_speakers=args.speakers),
        )
        result = pipeline.process_audio(
            source=args.audio_file,
            num_speakers=args.speakers,
        )
    except AudioLoadError as err:
        print(f"[ERROR] Invalid audio file: {err}", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.audio_file.stem

    txt_path = args.output_dir / f"{stem}_transcript.txt"
    json_path = args.output_dir / f"{stem}_transcript.json"
    txt_path.write_text(result.to_txt(), encoding="utf-8")
    json_path.write_text(
        result.to_json(extra_metadata={"source_file": args.audio_file.name}),
        encoding="utf-8",
    )

    if args.save_plots:
        for name, fig in (
            ("waveform", plot_waveform(result.audio, result.sample_rate, result.vad_chunks)),
            ("spectrogram", plot_spectrogram(result.audio, result.sample_rate)),
            ("mfcc", plot_mfcc(result.audio, result.sample_rate)),
        ):
            fig.savefig(args.output_dir / f"{stem}_{name}.png", dpi=150)
            plt.close(fig)

    print(result.to_txt())
    print(f"Saved TXT : {txt_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
