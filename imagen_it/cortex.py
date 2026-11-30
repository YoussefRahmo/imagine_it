"""Small asynchronous client and data parser for the EMOTIV Cortex API."""
from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Sequence, cast

logger = logging.getLogger(__name__)


class CortexWebSocket(Protocol):
    """The subset of the WebSocket interface used by CortexClient."""

    async def send(self, message: str) -> None:
        """Send a JSON-RPC request over the socket."""
        ...

    def __aiter__(self) -> AsyncIterator[str | bytes]:
        """Return the asynchronous stream of incoming messages."""
        ...


class CortexError(RuntimeError):
    """Base error for Cortex connection, protocol, and setup failures."""


class CortexAPIError(CortexError):
    """Error returned by a Cortex JSON-RPC method."""

    def __init__(self, method: str, code: Any, message: str):
        """Store the failed method and Cortex error details."""
        self.method = method
        self.code = code
        self.message = message
        super().__init__(f"Cortex {method} failed ({code}): {message}")


@dataclass(frozen=True)
class CortexEEGSample:
    """One raw EEG sample received from a Cortex EEG stream."""

    timestamp: float
    counter: int
    interpolated: bool
    eeg_uV: tuple[float, ...]
    raw_cq: Optional[float]
    markers: object


def parse_eeg_sample(
    message: Mapping[str, object],
    columns: Sequence[str],
    channels: Sequence[str],
) -> CortexEEGSample:
    """Parse one Cortex EEG message using the column order returned by subscribe."""
    raw_values = message.get("eeg")
    if not isinstance(raw_values, list):
        raise CortexError(
            f"Malformed Cortex EEG sample: expected {len(columns)} values, "
            "received no EEG array"
        )
    values = cast(list[Any], raw_values)
    if len(values) != len(columns):
        raise CortexError(
            f"Malformed Cortex EEG sample: expected {len(columns)} values, received {len(values)}"
        )

    # Cortex chooses the stream's column order; resolve names instead of assuming positions.
    column_names = [str(column).upper() for column in columns]
    if len(set(column_names)) != len(column_names):
        raise CortexError("Cortex returned duplicate EEG stream column names")
    indices = {name: index for index, name in enumerate(column_names)}

    # Counters and interpolation flags are required alongside the requested EEG channels.
    required = ["COUNTER", "INTERPOLATED", *[name.upper() for name in channels]]
    missing = [name for name in required if name not in indices]
    if missing:
        raise CortexError(f"Cortex EEG stream is missing required columns: {missing}")

    def numeric_value(name: str) -> float:
        """Read a finite numeric value from a named EEG column."""
        value = values[indices[name.upper()]]
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise CortexError(f"Cortex EEG column {name} is not numeric: {value!r}") from exc
        if not math.isfinite(result):
            raise CortexError(f"Cortex EEG column {name} is not finite: {value!r}")
        return result

    raw_timestamp = message.get("time")
    if not isinstance(raw_timestamp, (int, float)):
        raise CortexError("Cortex EEG sample has no valid timestamp")
    timestamp = float(raw_timestamp)
    if not math.isfinite(timestamp):
        raise CortexError("Cortex EEG sample timestamp is not finite")

    counter_value = numeric_value("COUNTER")
    interpolation_value = numeric_value("INTERPOLATED")
    if not counter_value.is_integer():
        raise CortexError(f"Cortex EEG counter is not an integer: {counter_value}")
    if interpolation_value not in (0.0, 1.0):
        raise CortexError(f"Cortex interpolation flag must be 0 or 1, got {interpolation_value}")

    raw_cq = None
    if "RAW_CQ" in indices and values[indices["RAW_CQ"]] is not None:
        raw_cq = numeric_value("RAW_CQ")
    markers: object = values[indices["MARKERS"]] if "MARKERS" in indices else ()
    return CortexEEGSample(
        timestamp=timestamp,
        counter=int(counter_value),
        interpolated=bool(interpolation_value),
        eeg_uV=tuple(numeric_value(channel) for channel in channels),
        raw_cq=raw_cq,
        markers=markers,
    )


class CortexClient:
    """Multiplex Cortex JSON-RPC responses and EEG notifications on one socket."""

    def __init__(self, websocket: CortexWebSocket, request_timeout_s: float = 20.0):
        """Create a client around an already-open secure WebSocket connection."""
        self._websocket = websocket
        self._request_timeout_s = request_timeout_s
        self._next_id = 1
        self._pending: Dict[int, asyncio.Future[Dict[str, Any]]] = {}
        self._eeg_messages: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._reader_error: Optional[Exception] = None

    async def start(self) -> None:
        """Start the background reader that routes responses and EEG samples."""
        if self._reader_task is not None:
            raise CortexError("Cortex client reader has already been started")
        self._reader_task = asyncio.create_task(self._read_messages())

    async def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Call one Cortex JSON-RPC method and return its result."""
        if self._reader_task is None:
            raise CortexError("Start the Cortex client before making requests")
        if self._reader_error is not None:
            raise CortexError(f"Cortex connection is unavailable: {self._reader_error}")

        request_id = self._next_id
        self._next_id += 1
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        request: Dict[str, Any] = {
            "id": request_id,
            "jsonrpc": "2.0",
            "method": method,
        }
        if params is not None:
            request["params"] = params

        try:
            await self._websocket.send(json.dumps(request))
            response = await asyncio.wait_for(future, timeout=self._request_timeout_s)
        except asyncio.TimeoutError as exc:
            raise CortexError(f"Cortex {method} timed out") from exc
        finally:
            self._pending.pop(request_id, None)
            if future.done() and not future.cancelled():
                # Retrieve a completed exception so timeouts/reader failures do not warn as unhandled.
                future.exception()

        if "error" in response:
            error = response["error"]
            raise CortexAPIError(method, error.get("code", "unknown"), error.get("message", str(error)))
        if "result" not in response:
            raise CortexError(f"Cortex {method} returned neither a result nor an error")
        return response["result"]

    async def next_eeg_message(self) -> Dict[str, Any]:
        """Wait for the next EEG data message or raise if the socket closes."""
        message = await self._eeg_messages.get()
        if message is None:
            detail = f": {self._reader_error}" if self._reader_error is not None else ""
            raise CortexError(f"Cortex EEG stream ended{detail}")
        return message

    async def close(self) -> None:
        """Stop the background message reader."""
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass

    async def _read_messages(self) -> None:
        """Read socket messages and deliver each response to its waiting request."""
        failure: Optional[Exception] = None
        try:
            async for raw_message in self._websocket:
                try:
                    raw_message_obj: Any = json.loads(raw_message)
                except (TypeError, json.JSONDecodeError) as exc:
                    raise CortexError("Cortex sent invalid JSON") from exc
                if not isinstance(raw_message_obj, dict):
                    raise CortexError("Cortex sent a JSON message that was not an object")
                message = cast(Dict[str, Any], raw_message_obj)

                if "warning" in message:
                    logger.warning("Cortex warning: %s", str(message["warning"]))
                # JSON-RPC replies carry an ID; stream notifications do not.
                request_id = message.get("id")
                if isinstance(request_id, int):
                    future = self._pending.get(request_id)
                    if future is not None and not future.done():
                        future.set_result(message)
                elif "eeg" in message:
                    # Preserve EEG notifications for the capture loop while requests are in flight.
                    self._eeg_messages.put_nowait(message)
                elif "error" in message:
                    logger.error("Unsolicited Cortex error: %s", str(message["error"]))
        except asyncio.CancelledError:
            failure = CortexError("Cortex message reader was stopped")
            raise
        except Exception as exc:
            failure = CortexError(f"Cortex WebSocket reader failed: {exc}")
        else:
            failure = CortexError("Cortex WebSocket closed")
        finally:
            self._reader_error = failure
            if failure is not None:
                for future in self._pending.values():
                    if not future.done():
                        future.set_exception(failure)
            self._eeg_messages.put_nowait(None)
