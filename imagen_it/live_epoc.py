"""Capture and preview live EPOC EEG through the local EMOTIV Cortex service."""
from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import logging
import os
import ssl
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import EPOC14
from .cortex import CortexClient, CortexEEGSample, CortexError, parse_eeg_sample
from .models import CCAClassifier

logger = logging.getLogger(__name__)
_CORTEX_URL = "wss://localhost:6868"
_DEFAULT_CHANNELS = ["O1", "O2", "P7", "P8"]


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for live EPOC capture."""
    parser = argparse.ArgumentParser(
        description="Read live EPOC EEG from EMOTIV Cortex and preview CCA guesses."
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
    parser.add_argument("--headset-id", help="Cortex headset ID; required if multiple EPOCs are connected")
    parser.add_argument("--output", type=Path, default=Path("data/epoc_live_raw.npz"),
                        help="path for the raw, continuous EEG capture")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the output file if it already exists")
    parser.add_argument("--ca-cert", type=Path,
                        help="optional EMOTIV Cortex root CA PEM file")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Reject invalid capture settings before connecting to Cortex."""
    timing_values = (args.window_s, args.decision_interval_s, args.duration_s)
    if any(not np.isfinite(value) or value <= 0 for value in timing_values):
        raise ValueError("window, decision interval, and duration must all be finite and positive")
    if len(args.frequencies) < 2:
        raise ValueError("provide at least two target frequencies")
    if any(not np.isfinite(frequency) or frequency <= 0 for frequency in args.frequencies):
        raise ValueError("target frequencies must be finite and positive")
    if len(set(args.frequencies)) != len(args.frequencies):
        raise ValueError("target frequencies must be unique")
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
    if args.ca_cert is not None and not args.ca_cert.is_file():
        raise FileNotFoundError(f"Cortex CA certificate not found: {args.ca_cert}")


def choose_epoc_headset(
    headsets: Sequence[Dict[str, Any]],
    requested_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Choose one connected Cortex headset exposing the 14 legacy EPOC sensors."""
    if requested_id:
        matches = [headset for headset in headsets if headset.get("id") == requested_id]
        if not matches:
            found = [str(headset.get("id", "<unknown>")) for headset in headsets]
            raise CortexError(f"Headset {requested_id!r} was not found; Cortex reported: {found}")
        candidates = matches
    else:
        # A full 14-sensor set distinguishes the legacy EPOC from other Cortex headsets.
        candidates = [
            headset for headset in headsets
            if set(EPOC14).issubset({str(name).upper() for name in headset.get("sensors", [])})
        ]

    candidates = [headset for headset in candidates if headset.get("status") == "connected"]
    if not candidates:
        ids = [f"{item.get('id', '<unknown>')} ({item.get('status', 'unknown')})" for item in headsets]
        raise CortexError(
            "No connected headset with the full 14 EPOC electrodes was found. "
            "Connect the EPOC in EMOTIV Launcher first. "
            f"Cortex reported: {ids or 'no headsets'}"
        )
    if len(candidates) > 1:
        ids = [str(headset.get("id")) for headset in candidates]
        raise CortexError(f"Several EPOC headsets are connected; choose one with --headset-id: {ids}")

    headset = candidates[0]
    if str(headset.get("connectedBy", "")).lower() in {"usb", "usb cable", "cable"}:
        raise CortexError("Cortex cannot open an EEG session over a USB data cable; use the EPOC receiver.")
    sensors = {str(name).upper() for name in headset.get("sensors", [])}
    missing = [channel for channel in EPOC14 if channel.upper() not in sensors]
    if missing:
        raise CortexError(f"Headset {headset.get('id')} is missing EPOC electrodes: {missing}")
    return headset


def _get_cortex_credentials() -> tuple[str, str]:
    """Read Cortex app credentials from environment variables without printing them."""
    client_id = os.environ.get("EMOTIV_CORTEX_CLIENT_ID")
    client_secret = os.environ.get("EMOTIV_CORTEX_CLIENT_SECRET")
    if (not client_id or not client_secret) and not sys.stdin.isatty():
        raise CortexError(
            "Set EMOTIV_CORTEX_CLIENT_ID and EMOTIV_CORTEX_CLIENT_SECRET for a non-interactive run."
        )
    # Prompt only for credentials that were not supplied in the environment.
    client_id = client_id or input("EMOTIV Cortex client ID: ").strip()
    client_secret = client_secret or getpass.getpass("EMOTIV Cortex client secret: ")
    if not client_id or not client_secret:
        raise CortexError("Cortex client ID and client secret are required.")
    return client_id, client_secret


def _sample_rate(headset: Dict[str, Any]) -> float:
    """Read and validate the EEG rate announced by Cortex for this headset."""
    settings = headset.get("settings", {})
    try:
        rate = float(settings["eegRate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CortexError(f"Cortex did not report a valid EEG sampling rate: {settings}") from exc
    if not np.isfinite(rate) or rate <= 0:
        raise CortexError(f"Cortex reported an invalid EEG sampling rate: {rate}")
    return rate


def _check_frequencies(frequencies: Sequence[float], fs: float) -> None:
    """Check that the requested targets and their first three harmonics fit the sample rate."""
    if any(frequency * 3 >= fs / 2 for frequency in frequencies):
        raise ValueError(
            f"CCA uses up to three harmonics; every target must be below {fs / 6:g} Hz "
            f"at this headset's {fs:g} Hz sampling rate"
        )


def save_raw_capture(
    path: Path,
    samples: Sequence[CortexEEGSample],
    channels: Sequence[str],
    fs: float,
    headset_id: str,
    complete: bool,
    overwrite: bool,
) -> None:
    """Save a continuous raw Cortex capture with timestamps and stream metadata."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} appeared while recording; refusing to overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    eeg = np.asarray([sample.eeg_uV for sample in samples], dtype=np.float64)
    np.savez_compressed(
        path,
        eeg_uV=eeg,
        timestamps_unix_s=np.asarray([sample.timestamp for sample in samples], dtype=np.float64),
        counter=np.asarray([sample.counter for sample in samples], dtype=np.int64),
        interpolated=np.asarray([sample.interpolated for sample in samples], dtype=np.bool_),
        raw_cq=np.asarray([
            np.nan if sample.raw_cq is None else sample.raw_cq for sample in samples
        ], dtype=np.float64),
        markers_json=np.asarray([json.dumps(sample.markers) for sample in samples], dtype=str),
        ch_names=np.asarray(channels, dtype=str),
        sampling_rate_hz=np.asarray(fs, dtype=np.float64),
        headset_id=np.asarray(headset_id, dtype=str),
        capture_complete=np.asarray(complete, dtype=np.bool_),
    )


async def _run_capture(args: argparse.Namespace) -> None:
    """Authenticate with Cortex, preview live CCA guesses, and save raw EEG."""
    try:
        import websockets
    except ImportError as exc:
        raise CortexError("Install the project dependencies to use live EPOC capture.") from exc

    client_id, client_secret = _get_cortex_credentials()
    ssl_context = ssl.create_default_context(cafile=str(args.ca_cert) if args.ca_cert else None)
    connection_opened = False
    try:
        socket_context = websockets.connect(_CORTEX_URL, ssl=ssl_context, open_timeout=10)
        async with socket_context as websocket:
            connection_opened = True
            client = CortexClient(websocket)
            await client.start()
            session_id: Optional[str] = None
            samples: List[CortexEEGSample] = []
            complete = False
            headset_id = ""
            channels = list(args.channels)
            fs = 0.0
            token: Optional[str] = None
            try:
                # Cortex requires app access approval before it will issue a session token.
                await client.request("getCortexInfo")
                access = await client.request("requestAccess", {
                    "clientId": client_id,
                    "clientSecret": client_secret,
                })
                if not access.get("accessGranted", False):
                    raise CortexError(
                        "Cortex app access is not approved yet. Approve this app in EMOTIV Launcher, "
                        "then run the command again."
                    )

                authorization = await client.request("authorize", {
                    "clientId": client_id,
                    "clientSecret": client_secret,
                })
                token_value = authorization.get("cortexToken")
                if not isinstance(token_value, str) or not token_value:
                    raise CortexError("Cortex authorization did not return an access token")
                token = token_value

                headsets = await client.request("queryHeadsets")
                headset = choose_epoc_headset(headsets, args.headset_id)
                headset_id = str(headset["id"])
                fs = _sample_rate(headset)
                _check_frequencies(args.frequencies, fs)
                if fs != 128:
                    logger.warning("This EPOC reports %.3f samples/s; the supplied v1.0 spec expects 128.", fs)
                logger.info("Using headset %s at %.3f samples/s.", headset_id, fs)

                # Create an active headset session before subscribing to raw EEG.
                session = await client.request("createSession", {
                    "cortexToken": token,
                    "headset": headset_id,
                    "status": "active",
                })
                session_id = session.get("id")
                if not session_id:
                    raise CortexError("Cortex did not return a session ID")

                subscription = await client.request("subscribe", {
                    "cortexToken": token,
                    "session": session_id,
                    "streams": ["eeg"],
                })
                failures = subscription.get("failure", [])
                eeg_failures = [failure for failure in failures if failure.get("streamName") == "eeg"]
                successes = [
                    item for item in subscription.get("success", [])
                    if item.get("streamName") == "eeg"
                ]
                if eeg_failures or not successes:
                    detail = eeg_failures[0].get("message", str(eeg_failures[0])) if eeg_failures else "no EEG stream returned"
                    raise CortexError(
                        f"Cortex could not start raw EEG streaming: {detail}. "
                        "The EEG stream requires an active session and an account license with EEG access."
                    )

                # Use Cortex's returned column order when parsing each notification.
                columns = successes[0].get("cols", [])
                missing_channels = [
                    channel for channel in channels
                    if channel.upper() not in {str(column).upper() for column in columns}
                ]
                if missing_channels:
                    raise CortexError(f"Cortex EEG stream does not include requested channels: {missing_channels}")

                decoder = CCAClassifier(np.asarray(args.frequencies), fs)
                window_samples = int(round(args.window_s * fs))
                if window_samples < 2:
                    raise ValueError("The analysis window must contain at least two EEG samples")
                rolling_window: deque[tuple[float, ...]] = deque(maxlen=window_samples)
                # Use a monotonic clock for run timing; EEG timestamps are wall-clock values.
                end_at = time.monotonic() + args.duration_s
                next_decision_at = time.monotonic()
                print(
                    f"Streaming from {headset_id}: {', '.join(channels)} at {fs:g} Hz. "
                    f"CCA guesses use a {args.window_s:g}s window; press Ctrl+C to stop.",
                    flush=True,
                )

                while time.monotonic() < end_at:
                    # Bound waits so the loop notices the requested stop time promptly.
                    timeout = min(1.0, end_at - time.monotonic())
                    try:
                        message = await asyncio.wait_for(client.next_eeg_message(), timeout=timeout)
                    except asyncio.TimeoutError:
                        continue
                    sample = parse_eeg_sample(message, columns, channels)
                    samples.append(sample)
                    rolling_window.append(sample.eeg_uV)
                    now = time.monotonic()
                    if len(rolling_window) == window_samples and now >= next_decision_at:
                        signal = np.asarray(rolling_window, dtype=np.float64).T[np.newaxis, ...]
                        target = int(decoder.scores(signal)[0].argmax())
                        print(
                            f"guess {args.frequencies[target]:g} Hz "
                            f"(sample {len(samples)}, {sample.timestamp:.3f})",
                            flush=True,
                        )
                        next_decision_at = now + args.decision_interval_s

                if not samples:
                    raise CortexError("Cortex EEG subscription ended without receiving any EEG samples")
                complete = True
            finally:
                try:
                    if samples:
                        # Save partial recordings too, including captures interrupted by an error.
                        save_raw_capture(
                            args.output, samples, channels, fs, headset_id, complete, args.overwrite
                        )
                        interpolated_count = sum(sample.interpolated for sample in samples)
                        print(
                            f"Saved {len(samples)} samples ({interpolated_count} interpolated) "
                            f"to {args.output}. This is continuous raw data, not labeled epochs.",
                            flush=True,
                        )
                finally:
                    try:
                        if session_id is not None and token is not None:
                            # Close the remote session even when capture or saving failed.
                            await client.request("updateSession", {
                                "cortexToken": token,
                                "session": session_id,
                                "status": "close",
                            })
                    except CortexError as exc:
                        logger.warning("Could not close the Cortex session cleanly: %s", exc)
                    await client.close()
    except OSError as exc:
        if connection_opened:
            raise
        raise CortexError(
            f"Could not connect to Cortex at {_CORTEX_URL}: {exc}. "
            "Start EMOTIV Launcher/Cortex, connect the headset, and verify its TLS certificate."
        ) from exc


def main() -> None:
    """Run the live EPOC command-line tool."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_args(args)
        asyncio.run(_run_capture(args))
    except KeyboardInterrupt:
        print("\nCapture stopped.", file=sys.stderr)
    except (CortexError, FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
