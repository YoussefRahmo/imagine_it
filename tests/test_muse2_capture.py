"""Tests for Muse 2 acquisition behavior without requiring physical hardware."""
from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType
from typing import List

import numpy as np
import pytest

from imagen_it.visual_imagery.capture import main
from imagen_it.visual_imagery.muse2 import Muse2Acquisition, Muse2Recording, save_recording


class FakeBoard:
    """Provide deterministic BrainFlow-like behavior for acquisition tests."""

    def __init__(self, data: np.ndarray, fail_start: bool = False) -> None:
        """Keep a test buffer and record resource lifecycle calls."""
        self.data = data
        self.fail_start = fail_start
        self.calls: List[str] = []
        self._read_count = 0

    def prepare_session(self) -> None:
        """Record session preparation."""
        self.calls.append("prepare")

    def start_stream(self) -> None:
        """Record stream start or simulate a connection failure."""
        self.calls.append("start")
        if self.fail_start:
            raise RuntimeError("simulated start failure")

    def get_board_data(self) -> np.ndarray:
        """Clear pre-capture data, then return the synthetic recording."""
        self.calls.append("read")
        self._read_count += 1
        if self._read_count == 1:
            return np.empty((8, 0))
        return self.data

    def stop_stream(self) -> None:
        """Record stream stop."""
        self.calls.append("stop")

    def release_session(self) -> None:
        """Record session release."""
        self.calls.append("release")


def install_fake_brainflow(monkeypatch: pytest.MonkeyPatch, board: FakeBoard) -> None:
    """Install a fake BrainFlow API in the import table."""
    package = ModuleType("brainflow")
    package.__path__ = []  # type: ignore[attr-defined]
    board_shim = ModuleType("brainflow.board_shim")

    class FakeBoardIds:
        MUSE_2_BOARD = 38

    class FakeInputParams:
        def __init__(self) -> None:
            """Provide the optional Bluetooth address field used by the adapter."""
            self.mac_address = ""

    class FakeBoardShim:
        def __new__(cls, board_id: int, params: FakeInputParams) -> FakeBoard:
            """Return the deterministic fake board."""
            assert board_id == FakeBoardIds.MUSE_2_BOARD
            return board

        @staticmethod
        def get_eeg_channels(board_id: int) -> List[int]:
            """Return the four synthetic EEG row indexes."""
            return [0, 1, 2, 3]

        @staticmethod
        def get_eeg_names(board_id: int) -> List[str]:
            """Return Muse 2 EEG channel names."""
            return ["TP9", "AF7", "AF8", "TP10"]

        @staticmethod
        def get_sampling_rate(board_id: int) -> int:
            """Return the configured synthetic sampling rate."""
            return 10

        @staticmethod
        def get_timestamp_channel(board_id: int) -> int:
            """Return the timestamp row index."""
            return 7

        @staticmethod
        def get_num_rows(board_id: int) -> int:
            """Return the synthetic board's row count."""
            return 8

    board_shim.BoardIds = FakeBoardIds
    board_shim.BoardShim = FakeBoardShim
    board_shim.BrainFlowInputParams = FakeInputParams
    monkeypatch.setitem(sys.modules, "brainflow", package)
    monkeypatch.setitem(sys.modules, "brainflow.board_shim", board_shim)


def synthetic_board_data(sample_count: int) -> np.ndarray:
    """Construct eight-row BrainFlow-shaped data with increasing timestamps."""
    data = np.zeros((8, sample_count), dtype=np.float64)
    data[:4] = np.arange(4 * sample_count, dtype=np.float64).reshape(4, sample_count)
    data[7] = np.arange(sample_count, dtype=np.float64) / 10
    return data


def skip_sleep(seconds: float) -> None:
    """Avoid real-time waiting while testing the capture loop."""
    return None


def test_capture_reads_eeg_and_timestamps_and_releases_board(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete capture selects EEG rows and always closes the session."""
    board = FakeBoard(synthetic_board_data(10))
    install_fake_brainflow(monkeypatch, board)
    monkeypatch.setattr("imagen_it.visual_imagery.muse2.time.sleep", skip_sleep)

    with Muse2Acquisition() as acquisition:
        assert acquisition.info.channel_names == ("TP9", "AF7", "AF8", "TP10")
        assert acquisition.info.sampling_rate == 10
        recording = acquisition.read_for(1)

    assert recording.eeg_data.shape == (4, 10)
    assert recording.timestamps.tolist() == pytest.approx(np.arange(10) / 10)
    assert board.calls == ["prepare", "start", "read", "read", "stop", "release"]


def test_failed_connection_releases_prepared_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed stream start propagates the error and releases prepared resources."""
    board = FakeBoard(synthetic_board_data(10), fail_start=True)
    install_fake_brainflow(monkeypatch, board)

    with pytest.raises(RuntimeError, match="simulated start failure"):
        Muse2Acquisition().connect()

    assert board.calls == ["prepare", "start", "release"]


def test_recording_requires_connection_and_positive_duration() -> None:
    """Invalid acquisition requests fail clearly before touching hardware."""
    acquisition = Muse2Acquisition()
    with pytest.raises(RuntimeError, match="Connect to Muse 2"):
        acquisition.read_for(1)

    with pytest.raises(ValueError, match="greater than zero"):
        acquisition.read_for(0)


def test_incomplete_capture_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short read is reported instead of being saved as a complete segment."""
    board = FakeBoard(synthetic_board_data(1))
    install_fake_brainflow(monkeypatch, board)
    monkeypatch.setattr("imagen_it.visual_imagery.muse2.time.sleep", skip_sleep)

    with Muse2Acquisition() as acquisition:
        with pytest.raises(RuntimeError, match="recording is incomplete"):
            acquisition.read_for(1)


def test_save_recording_preserves_raw_data_metadata_and_prevents_overwrite(
    tmp_path: Path,
) -> None:
    """The saved archive retains raw channels/timing and is not overwritten by default."""
    recording = Muse2Recording(
        eeg_data=np.ones((4, 3)),
        timestamps=np.asarray([1.0, 1.1, 1.2]),
        channel_names=("TP9", "AF7", "AF8", "TP10"),
        sampling_rate=256,
        captured_at_utc="2026-01-01T00:00:00+00:00",
    )
    output = tmp_path / "capture.npz"

    save_recording(recording, output)

    with np.load(output, allow_pickle=False) as saved:
        assert saved["eeg_raw"].shape == (4, 3)
        assert saved["channel_names"].tolist() == ["TP9", "AF7", "AF8", "TP10"]
        assert saved["sampling_rate"].item() == 256
        assert saved["recording_schema_version"].item() == 1
        assert "trial_labels" not in saved.files

    with pytest.raises(FileExistsError):
        save_recording(recording, output)


def test_recording_rejects_mismatched_or_non_monotonic_timestamps() -> None:
    """Malformed sample alignment and timestamp ordering cannot be persisted."""
    with pytest.raises(ValueError, match="Timestamp count"):
        Muse2Recording(
            eeg_data=np.ones((4, 3)),
            timestamps=np.asarray([1.0, 1.1]),
            channel_names=("TP9", "AF7", "AF8", "TP10"),
            sampling_rate=256,
            captured_at_utc="2026-01-01T00:00:00+00:00",
        )

    with pytest.raises(ValueError, match="strictly increasing"):
        Muse2Recording(
            eeg_data=np.ones((4, 3)),
            timestamps=np.asarray([1.0, 1.1, 1.1]),
            channel_names=("TP9", "AF7", "AF8", "TP10"),
            sampling_rate=256,
            captured_at_utc="2026-01-01T00:00:00+00:00",
        )


@pytest.mark.parametrize("sampling_rate", [0, -1, 256.5, float("nan")])
def test_recording_rejects_invalid_sampling_rates(sampling_rate: float) -> None:
    """Saved recordings require one finite, positive integer sampling rate."""
    with pytest.raises(ValueError, match="positive integer"):
        Muse2Recording(
            eeg_data=np.ones((4, 3)),
            timestamps=np.asarray([1.0, 1.1, 1.2]),
            channel_names=("TP9", "AF7", "AF8", "TP10"),
            sampling_rate=sampling_rate,
            captured_at_utc="2026-01-01T00:00:00+00:00",
        )


def test_non_monotonic_brainflow_timestamps_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream clock reset is reported instead of being saved as valid timing."""
    data = synthetic_board_data(10)
    data[7, 5] = data[7, 4]
    board = FakeBoard(data)
    install_fake_brainflow(monkeypatch, board)
    monkeypatch.setattr("imagen_it.visual_imagery.muse2.time.sleep", skip_sleep)

    with Muse2Acquisition() as acquisition:
        with pytest.raises(RuntimeError, match="timestamps are not strictly increasing"):
            acquisition.read_for(1)


def test_capture_cli_validates_duration_and_output(tmp_path: Path) -> None:
    """CLI validation rejects invalid durations before trying to connect hardware."""
    output = tmp_path / "capture.npz"
    with pytest.raises(SystemExit):
        main(["--output", str(output), "--seconds", "0"])
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path / "capture.csv")])
