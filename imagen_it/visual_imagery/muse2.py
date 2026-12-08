"""Muse 2 EEG acquisition through BrainFlow."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Muse2BoardInfo:
    """Describe the EEG channels and sampling rate reported by BrainFlow."""

    channel_names: Tuple[str, ...]
    sampling_rate: int


@dataclass(frozen=True)
class Muse2Recording:
    """Hold one continuous, unlabeled raw Muse 2 recording."""

    eeg_data: np.ndarray
    timestamps: np.ndarray
    channel_names: Tuple[str, ...]
    sampling_rate: int
    captured_at_utc: str

    def __post_init__(self) -> None:
        """Reject recordings whose signal, timing, or channel metadata disagree."""
        eeg_data = np.asarray(self.eeg_data, dtype=np.float64)
        timestamps = np.asarray(self.timestamps, dtype=np.float64)
        channel_names = tuple(self.channel_names)
        try:
            sampling_rate = float(self.sampling_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError("Sampling rate must be a positive integer") from exc
        if eeg_data.ndim != 2 or not all(eeg_data.shape):
            raise ValueError("EEG data must be a non-empty channels-by-samples array")
        if timestamps.ndim != 1 or timestamps.size != eeg_data.shape[1]:
            raise ValueError("Timestamp count must match the EEG sample count")
        if (
            len(channel_names) != eeg_data.shape[0]
            or any(not isinstance(name, str) or not name.strip() for name in channel_names)
            or len(set(channel_names)) != len(channel_names)
        ):
            raise ValueError("Channel names must match the EEG channel count")
        if (
            not np.isfinite(sampling_rate)
            or sampling_rate <= 0
            or not sampling_rate.is_integer()
        ):
            raise ValueError("Sampling rate must be a positive integer")
        if not np.isfinite(eeg_data).all() or not np.isfinite(timestamps).all():
            raise ValueError("Recording data and timestamps must be finite")
        if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0):
            raise ValueError("Recording timestamps must be strictly increasing")
        if not isinstance(self.captured_at_utc, str) or not self.captured_at_utc:
            raise ValueError("Capture timestamp must be a non-empty string")
        object.__setattr__(self, "eeg_data", np.ascontiguousarray(eeg_data))
        object.__setattr__(self, "timestamps", np.ascontiguousarray(timestamps))
        object.__setattr__(self, "channel_names", channel_names)
        object.__setattr__(self, "sampling_rate", int(sampling_rate))


class Muse2Acquisition:
    """Connect to Muse 2, read a continuous EEG segment, and release resources."""

    def __init__(self, mac_address: Optional[str] = None) -> None:
        """Create an unopened acquisition client, optionally selecting a headset."""
        self._mac_address = mac_address
        self._board = None
        self._info: Optional[Muse2BoardInfo] = None
        self._eeg_channels: Tuple[int, ...] = ()
        self._timestamp_channel: Optional[int] = None

    @property
    def info(self) -> Muse2BoardInfo:
        """Return headset metadata after a successful connection."""
        if self._info is None:
            raise RuntimeError("Muse 2 is not connected")
        return self._info

    def connect(self) -> Muse2BoardInfo:
        """Prepare the Muse 2 stream and query its actual EEG configuration."""
        if self._board is not None:
            raise RuntimeError("Muse 2 is already connected")

        from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

        board_id = BoardIds.MUSE_2_BOARD
        params = BrainFlowInputParams()
        if self._mac_address:
            params.mac_address = self._mac_address
        board = BoardShim(board_id, params)

        with ExitStack() as cleanup:
            board.prepare_session()
            cleanup.callback(board.release_session)
            board.start_stream()
            cleanup.callback(board.stop_stream)

            eeg_channels = tuple(BoardShim.get_eeg_channels(board_id))
            channel_names = tuple(BoardShim.get_eeg_names(board_id))
            sampling_rate = int(BoardShim.get_sampling_rate(board_id))
            timestamp_channel = int(BoardShim.get_timestamp_channel(board_id))
            row_count = int(BoardShim.get_num_rows(board_id))

            if (
                not eeg_channels
                or len(eeg_channels) != len(channel_names)
                or len(set(eeg_channels)) != len(eeg_channels)
                or len(set(channel_names)) != len(channel_names)
                or any(not name for name in channel_names)
            ):
                raise RuntimeError(
                    "BrainFlow returned inconsistent Muse 2 EEG channel metadata"
                )
            if (
                sampling_rate <= 0
                or row_count <= 0
                or timestamp_channel < 0
                or timestamp_channel >= row_count
                or timestamp_channel in eeg_channels
            ):
                raise RuntimeError("BrainFlow returned invalid Muse 2 stream metadata")
            if any(channel < 0 or channel >= row_count for channel in eeg_channels):
                raise RuntimeError("BrainFlow returned an invalid Muse 2 EEG channel index")

            info = Muse2BoardInfo(channel_names, sampling_rate)
            cleanup.pop_all()

        self._board = board
        self._info = info
        self._eeg_channels = eeg_channels
        self._timestamp_channel = timestamp_channel
        return info

    def read_for(self, seconds: float) -> Muse2Recording:
        """Capture a fresh continuous segment and reject incomplete or malformed data."""
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("Recording duration must be finite and greater than zero")
        if self._board is None or self._info is None or self._timestamp_channel is None:
            raise RuntimeError("Connect to Muse 2 before requesting a recording")

        self._board.get_board_data()
        captured_at_utc = datetime.now(timezone.utc).isoformat()
        time.sleep(seconds)
        data = np.asarray(self._board.get_board_data(), dtype=np.float64)

        if data.ndim != 2:
            raise RuntimeError(f"BrainFlow returned data with {data.ndim} dimensions; expected 2")
        required_rows = max((*self._eeg_channels, self._timestamp_channel)) + 1
        if data.shape[0] < required_rows:
            raise RuntimeError(
                f"BrainFlow returned {data.shape[0]} rows; expected at least {required_rows}"
            )

        eeg_data = np.ascontiguousarray(data[list(self._eeg_channels), :])
        timestamps = np.ascontiguousarray(data[self._timestamp_channel, :])
        expected_samples = int(round(seconds * self._info.sampling_rate))
        minimum_samples = max(
            1, expected_samples - max(1, int(expected_samples * 0.02))
        )
        if eeg_data.shape[1] < minimum_samples:
            raise RuntimeError(
                "Muse 2 recording is incomplete: "
                f"received {eeg_data.shape[1]} samples, expected about {expected_samples}"
            )
        if not np.isfinite(eeg_data).all() or not np.isfinite(timestamps).all():
            raise RuntimeError("Muse 2 recording contains non-finite EEG or timestamps")
        if eeg_data.shape[1] != timestamps.size:
            raise RuntimeError("Muse 2 EEG and timestamp sample counts do not match")
        if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0):
            raise RuntimeError("Muse 2 timestamps are not strictly increasing")

        return Muse2Recording(
            eeg_data=eeg_data,
            timestamps=timestamps,
            channel_names=self._info.channel_names,
            sampling_rate=self._info.sampling_rate,
            captured_at_utc=captured_at_utc,
        )

    def close(self) -> None:
        """Stop streaming and release the BrainFlow session if connected."""
        board = self._board
        self._board = None
        self._info = None
        self._eeg_channels = ()
        self._timestamp_channel = None
        if board is None:
            return

        with ExitStack() as cleanup:
            cleanup.callback(board.release_session)
            cleanup.callback(board.stop_stream)

    def __enter__(self) -> "Muse2Acquisition":
        """Connect when used as a context manager."""
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Release hardware resources when leaving a context manager."""
        self.close()


def save_recording(
    recording: Muse2Recording, output_path: Path, overwrite: bool = False
) -> None:
    """Save raw EEG and acquisition metadata to a compressed NumPy archive."""
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".npz":
        raise ValueError("Recording output path must use the .npz extension")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if overwrite else "xb"
    with output_path.open(mode) as output_file:
        np.savez_compressed(
            output_file,
            eeg_raw=recording.eeg_data,
            timestamps=recording.timestamps,
            channel_names=np.asarray(recording.channel_names, dtype=str),
            sampling_rate=np.asarray(recording.sampling_rate, dtype=np.int64),
            captured_at_utc=np.asarray(recording.captured_at_utc, dtype=str),
            board_name=np.asarray("Muse 2", dtype=str),
            signal_units=np.asarray("microvolts (BrainFlow EEG output)", dtype=str),
            recording_schema_version=np.asarray(1, dtype=np.int64),
        )
