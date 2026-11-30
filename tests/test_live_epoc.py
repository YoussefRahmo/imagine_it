"""Tests for parsing Cortex EEG messages and routing its JSON-RPC stream."""
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from imagen_it.config import EPOC14
from imagen_it.cortex import CortexClient, CortexError, parse_eeg_sample
from imagen_it.live_epoc import _validate_args, build_parser, choose_epoc_headset, save_raw_capture
from imagen_it.models import CCAClassifier


class FakeWebSocket:
    """Tiny asynchronous WebSocket stand-in for Cortex client tests."""

    def __init__(self):
        """Create an incoming-message queue."""
        self.messages: asyncio.Queue[Optional[str]] = asyncio.Queue()

    def __aiter__(self) -> "FakeWebSocket":
        """Return this object as an asynchronous message iterator."""
        return self

    async def __anext__(self) -> str:
        """Wait for the next fake incoming WebSocket message."""
        message = await self.messages.get()
        if message is None:
            raise StopAsyncIteration
        return message

    async def send(self, message: str) -> None:
        """Respond to a fake JSON-RPC request and enqueue an EEG notification."""
        request: Dict[str, Any] = json.loads(message)
        await self.messages.put(json.dumps({
            "id": request["id"],
            "jsonrpc": "2.0",
            "result": {"ready": True},
        }))
        await self.messages.put(json.dumps({
            "eeg": [1, 0, *[float(index) for index in range(len(EPOC14))], 0, 0, []],
            "sid": "session",
            "time": 123.0,
        }))


def _sample_message(columns: List[str]) -> Dict[str, Any]:
    """Build a valid Cortex EEG message for the supplied ordered columns."""
    data: Dict[str, Any] = {
        "COUNTER": 7,
        "INTERPOLATED": 0,
        "RAW_CQ": 3,
        "MARKER_HARDWARE": 0,
        "MARKERS": [],
    }
    data.update({channel: float(index + 1) for index, channel in enumerate(EPOC14)})
    return {
        "eeg": [data[column] for column in columns],
        "sid": "session",
        "time": 123.5,
    }


def test_parse_eeg_sample_uses_subscribe_column_order():
    """Selected EEG values are read by column name, not assumed positions."""
    columns = ["COUNTER", "INTERPOLATED", *EPOC14, "RAW_CQ", "MARKER_HARDWARE", "MARKERS"]
    sample = parse_eeg_sample(_sample_message(columns), columns, ["O1", "O2", "P7", "P8"])

    assert sample.timestamp == 123.5
    assert sample.counter == 7
    assert sample.eeg_uV == (7.0, 8.0, 6.0, 9.0)
    assert sample.raw_cq == 3.0
    assert sample.interpolated is False


def test_parse_eeg_sample_rejects_missing_channels():
    """A stream lacking a requested electrode fails clearly."""
    columns = ["COUNTER", "INTERPOLATED", "O1"]
    message: Dict[str, Any] = {"eeg": [1, 0, 2], "time": 1.0}

    with pytest.raises(CortexError, match="missing required columns"):
        parse_eeg_sample(message, columns, ["O1", "O2"])


def test_cortex_client_routes_rpc_responses_and_eeg_messages():
    """Cortex RPC replies and live samples are separated from one socket."""
    async def exercise_client():
        """Run one fake RPC request and retrieve its EEG notification."""
        websocket = FakeWebSocket()
        client = CortexClient(websocket)
        await client.start()
        try:
            assert await client.request("queryHeadsets") == {"ready": True}
            message = await client.next_eeg_message()
            assert message["sid"] == "session"
        finally:
            await client.close()

    asyncio.run(exercise_client())


def test_choose_epoc_headset_requires_connected_full_sensor_set():
    """The selected device must be connected and expose all 14 EPOC sensors."""
    headset: Dict[str, Any] = {
        "id": "EPOC-123",
        "status": "connected",
        "connectedBy": "dongle",
        "sensors": list(EPOC14),
        "settings": {"eegRate": 128},
    }

    assert choose_epoc_headset([headset])["id"] == "EPOC-123"
    with pytest.raises(CortexError, match="No connected headset"):
        choose_epoc_headset([{**headset, "status": "discovered"}])


@pytest.mark.parametrize(
    ("option", "value", "frequency_value"),
    [
        ("--window-s", "nan", None),
        ("--decision-interval-s", "inf", None),
        ("--duration-s", "nan", None),
        (None, None, "nan"),
        (None, None, "inf"),
    ],
)
def test_capture_validation_rejects_non_finite_values(
    option: Optional[str], value: Optional[str], frequency_value: Optional[str], tmp_path: Path
):
    """NaN and infinity are rejected before Cortex setup or capture starts."""
    frequency_values = [frequency_value or "8", "10"]
    argv = ["--frequencies", *frequency_values, "--output", str(tmp_path / "capture.npz")]
    if option is not None and value is not None:
        argv.extend([option, value])
    args = build_parser().parse_args(argv)

    with pytest.raises(ValueError, match="finite and positive"):
        _validate_args(args)


def test_raw_capture_saves_continuous_samples_without_trial_labels(tmp_path: Path):
    """Saved live captures preserve sample metadata and are not mislabeled as epochs."""
    columns = ["COUNTER", "INTERPOLATED", *EPOC14, "RAW_CQ", "MARKER_HARDWARE", "MARKERS"]
    sample = parse_eeg_sample(_sample_message(columns), columns, ["O1", "O2", "P7", "P8"])
    output = tmp_path / "capture.npz"

    save_raw_capture(output, [sample], ["O1", "O2", "P7", "P8"], 128.0, "EPOC-123", True, False)

    with np.load(output) as capture:
        assert capture["eeg_uV"].shape == (1, 4)
        assert capture["timestamps_unix_s"].tolist() == [123.5]
        assert capture["capture_complete"].item()
        assert "y" not in capture.files


def test_cca_preview_selects_matching_frequency_from_live_window():
    """The live preview's single-window input predicts its matching SSVEP frequency."""
    fs = 128.0
    frequencies = np.asarray([8.0, 10.0, 12.0])
    times = np.arange(256) / fs
    signal = 2 * np.pi * 10.0 * times
    trial = np.stack([
        np.sin(signal),
        np.cos(signal),
        np.sin(signal) + 0.25 * np.cos(signal),
        np.cos(signal) - 0.1 * np.sin(signal),
    ])

    scores = CCAClassifier(frequencies, fs).scores(trial[np.newaxis, ...])

    assert scores.shape == (1, 3)
    assert int(scores[0].argmax()) == 1
