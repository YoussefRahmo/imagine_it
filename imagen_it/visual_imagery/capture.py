"""Command-line utility for testing Muse 2 connectivity and raw EEG capture."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional, Sequence

from imagen_it.visual_imagery.muse2 import Muse2Acquisition, save_recording


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for a short unlabeled capture."""
    parser = argparse.ArgumentParser(
        description=(
            "Check Muse 2 connectivity and save a continuous raw EEG segment. "
            "This is a hardware test, not a labeled imagery experiment."
        )
    )
    parser.add_argument("--output", required=True, type=Path, help="output .npz path")
    parser.add_argument("--seconds", type=float, default=10.0, help="capture duration (default: 10)")
    parser.add_argument("--mac-address", help="optional Muse 2 Bluetooth MAC address")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Connect, capture, and save a raw Muse 2 recording."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and greater than zero")
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must use the .npz extension")
    if args.output.exists() and not args.overwrite:
        parser.error(f"output already exists (use --overwrite to replace): {args.output}")

    print("Connecting to Muse 2 through BrainFlow...")
    with Muse2Acquisition(mac_address=args.mac_address) as acquisition:
        info = acquisition.info
        print(
            f"Connected: {', '.join(info.channel_names)} at "
            f"{info.sampling_rate} Hz. Recording for {args.seconds:g} seconds."
        )
        recording = acquisition.read_for(args.seconds)

    save_recording(recording, args.output, overwrite=args.overwrite)
    print(
        f"Saved {recording.eeg_data.shape[1]} samples across "
        f"{len(recording.channel_names)} channels to {args.output}"
    )
    print("This file is unlabeled raw data; it is not training data until trials are labeled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
