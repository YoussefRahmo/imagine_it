"""Acquisition adapter interfaces plus hardware-free mock acquisition."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import mne
import numpy as np


@dataclass(frozen=True)
class AcquisitionInfo:
    """Describe channels, units, reference, and sampling rate for a stream."""

    channel_names: tuple[str, ...]
    sampling_rate: float
    reference: str
    units: str


class AcquisitionAdapter(ABC):
    """Define the common lifecycle and read interface for acquisition sources."""

    @abstractmethod
    def connect(self) -> AcquisitionInfo:
        """Connect and return the source's verified channel configuration."""
        raise NotImplementedError

    @abstractmethod
    def read_raw(self, duration_seconds: float) -> mne.io.RawArray:
        """Read a finite continuous segment as one internally standardized Raw."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release source resources."""
        raise NotImplementedError


class MockAcquisition(AcquisitionAdapter):
    """Generate a deterministic synthetic Raw for tests and pipeline demos."""

    def __init__(
        self,
        channel_names: tuple[str, ...] = ("TP9", "AF7", "AF8", "TP10"),
        sampling_rate: float = 256.0,
        seed: int = 7,
    ) -> None:
        """Initialize mock metadata and a reproducible random generator."""
        self.channel_names = channel_names
        self.sampling_rate = float(sampling_rate)
        self.rng = np.random.default_rng(seed)
        self.connected = False

    def connect(self) -> AcquisitionInfo:
        """Mark the mock connected and return synthetic metadata."""
        self.connected = True
        return AcquisitionInfo(
            tuple(self.channel_names),
            self.sampling_rate,
            "average",
            "V",
        )

    def read_raw(self, duration_seconds: float) -> mne.io.RawArray:
        """Create finite Gaussian EEG with a standard montage where possible."""
        if not self.connected:
            raise RuntimeError("Mock acquisition is not connected")
        if not np.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("Duration must be finite and greater than zero")
        sample_count = int(round(duration_seconds * self.sampling_rate))
        data = self.rng.normal(0.0, 1e-6, (len(self.channel_names), sample_count))
        info = mne.create_info(list(self.channel_names), self.sampling_rate, "eeg")
        raw = mne.io.RawArray(data, info, verbose=False)
        try:
            raw.set_montage(mne.channels.make_standard_montage("standard_1020"),
                            on_missing="warn")
        except ValueError:
            pass
        return raw

    def close(self) -> None:
        """Mark the mock source disconnected."""
        self.connected = False
