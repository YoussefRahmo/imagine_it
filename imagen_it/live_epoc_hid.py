"""Capture live EPOC EEG directly from its USB receiver without Cortex."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .config import EPOC14
from .models import CCAClassifier

_DEFAULT_CHANNELS = ["O1", "O2", "P7", "P8"]
_SAMPLE_RATE = 128.0


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for direct HID capture."""
    parser = argparse.ArgumentParser(
        description="Read live EPOC EEG from its paired USB receiver without Cortex."
    )
    parser.add_argument("--frequencies", type=float, nargs="+", required=True,
                        help="flicker frequencies in Hz, in the same order used by your display")
    parser.add_argument("--channels", nargs="+", default=_DEFAULT_CHANNELS,
                        help="EPOC electrode names to decode (default: O1 O2 P7 P8)")
    parser.add_argument("--window-s", type=float, default=2.0,
                        help="EEG seconds in each rolling CCA decision (default: 2)")
    parser.add_argument("--decision-interval-s", type=float, default=0.25,
                        help="minimum seconds between guesses (default: 0.25)")
    parser.add_argument("--duration-s", type=float, default=60.0,
                        help="capture duration; Ctrl+C also stops and saves (default: 60)")
    parser.add_argument("--serial", help="USB receiver serial number for device selection")
    parser.add_argument("--research-key", action="store_true",
                        help="use the research-edition EPOC AES key schema")
    parser.add_argument("--output", type=Path, default=Path("data/epoc_hid_live_raw.npz"),
                        help="path for the raw, continuous EEG capture")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the output file if it already exists")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Reject invalid capture settings before opening the USB receiver."""
    timing_values = (args.window_s, args.decision_interval_s, args.duration_s)
    if any(not np.isfinite(value) or value <= 0 for value in timing_values):
        raise ValueError("window, decision interval, and duration must all be positive")
    if len(args.frequencies) < 2:
        raise ValueError("provide at least two target frequencies")
    if any(not np.isfinite(frequency) or frequency <= 0 for frequency in args.frequencies):
        raise ValueError("target frequencies must be finite and positive")
    if len(set(args.frequencies)) != len(args.frequencies):
        raise ValueError("target frequencies must be unique")
    if any(frequency * 3 >= _SAMPLE_RATE / 2 for frequency in args.frequencies):
        raise ValueError("every target frequency must be below 21.33 Hz for three-harmonic CCA at 128 Hz")
    if not args.channels:
        raise ValueError("at least one EEG channel is required")
    if len({channel.upper() for channel in args.channels}) != len(args.channels):
        raise ValueError("channel names must be unique")
    if any(channel.upper() not in {name.upper() for name in EPOC14} for channel in args.channels):
        raise ValueError(f"channels must be EPOC electrodes: {EPOC14}")
    if args.output.suffix.lower() != ".npz":
        raise ValueError("raw capture output must use the .npz extension")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} already exists; choose another path or pass --overwrite")


def select_channel_values(
    values: Sequence[float],
    source_channels: Sequence[str],
    channels: Sequence[str],
) -> tuple[float, ...]:
    """Select channel values by name, validating the reader's sample shape."""
    if len(values) != len(source_channels):
        raise ValueError(
            f"direct EPOC reader returned {len(values)} values for "
            f"{len(source_channels)} channels"
        )
    # The reader's canonical channel order may differ from the user's requested order.
    indices = {name.upper(): index for index, name in enumerate(source_channels)}
    missing = [channel for channel in channels if channel.upper() not in indices]
    if missing:
        raise ValueError(f"direct EPOC reader did not provide requested channels: {missing}")
    selected = tuple(float(values[indices[channel.upper()]]) for channel in channels)
    if not all(np.isfinite(value) for value in selected):
        raise ValueError("direct EPOC reader returned non-finite EEG values")
    return selected


def save_raw_capture(
    path: Path,
    samples: Sequence[Mapping[str, Any]],
    channels: Sequence[str],
    device_serial: str,
    complete: bool,
    overwrite: bool,
) -> None:
    """Save continuous raw-level samples and contact metadata from openepoc."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} appeared while recording; refusing to overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        eeg_raw=np.asarray([sample["values"] for sample in samples], dtype=np.float64),
        timestamps_unix_s=np.asarray([sample["t"] for sample in samples], dtype=np.float64),
        counter=np.asarray([sample["counter"] for sample in samples], dtype=np.int64),
        contact_quality_json=np.asarray([
            json.dumps(sample["quality"], sort_keys=True) for sample in samples
        ], dtype=str),
        gyro=np.asarray([sample["gyro"] for sample in samples], dtype=np.int64),
        battery=np.asarray([
            -1 if sample["battery"] is None else sample["battery"] for sample in samples
        ], dtype=np.int16),
        ch_names=np.asarray(channels, dtype=str),
        sampling_rate_hz=np.asarray(_SAMPLE_RATE, dtype=np.float64),
        device_serial=np.asarray(device_serial, dtype=str),
        # Keep units explicit: the upstream decoder's values are not calibrated microvolts.
        signal_units=np.asarray("openepoc raw levels (not calibrated microvolts)", dtype=str),
        capture_complete=np.asarray(complete, dtype=np.bool_),
    )


def _load_openepoc() -> Any:
    """Import the optional direct-HID reader with an actionable dependency error."""
    try:
        import openepoc
    except ImportError as exc:
        raise RuntimeError(
            "The direct EPOC reader is not installed. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return openepoc


def _run_capture(args: argparse.Namespace) -> None:
    """Read from the paired receiver, show CCA guesses, and save the raw stream."""
    openepoc = _load_openepoc()
    try:
        target = openepoc.find_dongle(serial=args.serial)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}. Check that the paired USB receiver is plugged in and visible to Windows, "
            "and close Cortex or other Emotiv software that may be using it."
        ) from exc
    # openepoc derives the AES key from this receiver/headset serial.
    device_serial = str(target.get("serial_number") or args.serial or "")
    if not device_serial:
        raise RuntimeError("The USB receiver did not report a serial number needed to decrypt its EEG.")
    source_channels = tuple(openepoc.CHANNELS)
    channels = list(args.channels)
    # The reader is a generator; closing it below releases the HID handle.
    reader = openepoc.read_from_hid(
        serial=device_serial,
        is_research=args.research_key,
        path=target["path"],
    )
    decoder = CCAClassifier(np.asarray(args.frequencies), _SAMPLE_RATE)
    window_samples = int(round(args.window_s * _SAMPLE_RATE))
    if window_samples < 2:
        raise ValueError("The analysis window must contain at least two EEG samples")

    samples: list[Dict[str, Any]] = []
    # A bounded deque holds only the samples needed for the current rolling decision.
    rolling_window: deque[tuple[float, ...]] = deque(maxlen=window_samples)
    complete = False
    started_at = time.monotonic()
    end_at = started_at + args.duration_s
    next_decision_at = started_at
    print(
        f"Reading from EPOC receiver {device_serial}: {', '.join(channels)} at "
        f"{_SAMPLE_RATE:g} Hz. CCA guesses use a {args.window_s:g}s window; "
        "press Ctrl+C to stop.",
        flush=True,
    )
    try:
        while time.monotonic() < end_at:
            sample = next(reader)
            selected = select_channel_values(
                sample["values"], source_channels, channels
            )
            samples.append({
                "values": selected,
                "t": float(sample["t"]),
                "counter": int(sample["counter"]),
                "quality": sample["quality"],
                "gyro": sample["gyro"],
                "battery": sample["battery"],
            })
            rolling_window.append(selected)
            now = time.monotonic()
            # Wait for one full window before classifying and throttle successive guesses.
            if len(rolling_window) == window_samples and now >= next_decision_at:
                signal = np.asarray(rolling_window, dtype=np.float64).T[np.newaxis, ...]
                target_index = int(decoder.scores(signal)[0].argmax())
                print(
                    f"guess {args.frequencies[target_index]:g} Hz "
                    f"(sample {len(samples)}, {sample['t']:.3f})",
                    flush=True,
                )
                next_decision_at = now + args.decision_interval_s
        complete = True
        if not samples:
            raise RuntimeError("The USB receiver did not provide any EEG samples")
    finally:
        reader.close()
        if samples:
            # Save collected samples even if Ctrl+C or a later stream error stopped capture.
            save_raw_capture(
                args.output, samples, channels, device_serial, complete, args.overwrite
            )
            print(
                f"Saved {len(samples)} samples to {args.output}. Values are raw levels, "
                "not calibrated microvolts; this is continuous data without trial labels.",
                flush=True,
            )


def main() -> None:
    """Run the direct HID EPOC command-line tool."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_args(args)
        _run_capture(args)
    except KeyboardInterrupt:
        print("\nCapture stopped.", file=sys.stderr)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
