"""Tests for the no-Cortex live EPOC reader integration."""
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, Optional

import numpy as np
import pytest

from imagen_it.config import EPOC14
from imagen_it.live_epoc_hid import (
    _run_capture,
    build_parser,
    save_raw_capture,
    select_channel_values,
    _validate_args,
)


def _sample(index: int) -> Dict[str, Any]:
    """Make one synthetic upstream-shaped sample."""
    return {
        "t": 1000.0 + index / 128,
        "counter": index,
        "values": [float(channel_index + index) for channel_index in range(14)],
        "quality": {"O1": 4},
        "gyro": (1, -1),
        "battery": None,
    }


def test_select_channel_values_matches_by_name():
    """Channel selection follows the upstream reader's named channel order."""
    values = tuple(float(index) for index in range(len(EPOC14)))

    assert select_channel_values(values, EPOC14, ["O1", "O2", "P7", "P8"]) == (
        6.0, 7.0, 5.0, 8.0
    )


def test_select_channel_values_rejects_wrong_sample_shape():
    """Malformed upstream sample lengths fail rather than mislabeling channels."""
    with pytest.raises(ValueError, match="returned 2 values for 14 channels"):
        select_channel_values([1.0, 2.0], EPOC14, ["O1"])


def test_save_raw_capture_preserves_data_and_raw_units(tmp_path: Path):
    """Saved captures identify raw units and contain no fabricated trial labels."""
    output = tmp_path / "capture.npz"
    sample = _sample(0)
    sample["values"] = [sample["values"][index] for index in (6, 7, 5, 8)]

    save_raw_capture(output, [sample], ["O1", "O2", "P7", "P8"], "receiver-1", True, False)

    with np.load(output) as capture:
        assert capture["eeg_raw"].tolist() == [[6.0, 7.0, 5.0, 8.0]]
        assert capture["ch_names"].tolist() == ["O1", "O2", "P7", "P8"]
        assert capture["device_serial"].item() == "receiver-1"
        assert "not calibrated microvolts" in capture["signal_units"].item()
        assert capture["battery"].tolist() == [-1]
        assert capture["capture_complete"].item()
        assert "y" not in capture.files


def test_run_capture_reads_hid_samples_and_saves_without_cortex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The capture loop reads, decodes, and saves through the direct reader API."""
    class FakeReader:
        def __init__(self) -> None:
            """Set up a finite reader for the test samples."""
            self.samples: Iterator[Dict[str, Any]] = iter(_sample(index) for index in range(2))
            self.closed = False

        def __iter__(self) -> "FakeReader":
            """Return this reader as its own iterator."""
            return self

        def __next__(self) -> Dict[str, Any]:
            """Return the next synthetic EEG sample."""
            return next(self.samples)

        def close(self) -> None:
            """Record that the stream was closed."""
            self.closed = True

    reader = FakeReader()

    def find_fake_dongle(serial: Optional[str]) -> Dict[str, Any]:
        """Return a synthetic USB receiver descriptor."""
        return {"serial_number": "receiver-1", "path": b"hid-path"}

    def read_fake_hid(**kwargs: Any) -> FakeReader:
        """Return the synthetic sample stream."""
        return reader

    fake_openepoc = SimpleNamespace(
        CHANNELS=tuple(EPOC14),
        find_dongle=find_fake_dongle,
        read_from_hid=read_fake_hid,
    )

    def load_fake_openepoc() -> SimpleNamespace:
        """Return the fake upstream package interface."""
        return fake_openepoc

    monkeypatch.setattr("imagen_it.live_epoc_hid._load_openepoc", load_fake_openepoc)

    class FakeCCA:
        def __init__(self, frequencies: np.ndarray, sample_rate: float) -> None:
            """Store the CCA configuration supplied by the capture loop."""
            self.frequencies = frequencies
            self.sample_rate = sample_rate

        def scores(self, signal: np.ndarray) -> np.ndarray:
            """Return deterministic scores after checking the rolling shape."""
            assert signal.shape == (1, 4, 2)
            return np.asarray([[0.1, 0.9]])

    monkeypatch.setattr("imagen_it.live_epoc_hid.CCAClassifier", FakeCCA)
    clock_values = iter([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])

    def fake_monotonic() -> float:
        """Advance the fake wall clock through two samples."""
        return next(clock_values)

    monkeypatch.setattr("imagen_it.live_epoc_hid.time.monotonic", fake_monotonic)
    args = build_parser().parse_args([
        "--frequencies", "8", "10",
        "--window-s", str(2 / 128),
        "--duration-s", "1",
        "--output", str(tmp_path / "hid.npz"),
    ])

    _run_capture(args)

    assert reader.closed
    with np.load(args.output) as capture:
        assert capture["eeg_raw"].shape == (2, 4)
        assert capture["capture_complete"].item()


def test_validate_rejects_frequency_outside_cca_harmonic_range(tmp_path: Path):
    """Targets above the available three-harmonic Nyquist range are rejected."""
    args = build_parser().parse_args([
        "--frequencies", "8", "22",
        "--output", str(tmp_path / "capture.npz"),
    ])

    with pytest.raises(ValueError, match="below 21.33 Hz"):
        _validate_args(args)
