"""Device profiles and channel-subset helpers for simulated EEG headsets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import mne
import yaml


@dataclass(frozen=True)
class DeviceProfile:
    """Describe one acquisition configuration and its requested EEG montage."""

    name: str
    channel_names: tuple[str, ...]
    sampling_rate: int
    reference: str
    electrode_type: str
    units: str
    montage: str = "standard_1020"
    resample_rate: int = 256
    filter_low_hz: float = 1.0
    filter_high_hz: float = 40.0
    power_line_hz: float = 50.0
    window_seconds: float = 4.0


def load_profiles(path: Path) -> dict[str, DeviceProfile]:
    """Load device profiles from a YAML file and validate required fields."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Device profile YAML must contain a top-level mapping")
    profiles: dict[str, DeviceProfile] = {}
    for profile_id, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"Profile {profile_id!r} must be a mapping")
        required = {"name", "channels", "sampling_rate", "reference", "electrode_type", "units"}
        missing = required.difference(values)
        if missing:
            raise ValueError(
                f"Profile {profile_id!r} is missing: {', '.join(sorted(missing))}"
            )
        channels = tuple(str(name) for name in values["channels"])
        profiles[str(profile_id)] = DeviceProfile(
            name=str(values["name"]),
            channel_names=channels,
            sampling_rate=int(values["sampling_rate"]),
            reference=str(values["reference"]),
            electrode_type=str(values["electrode_type"]),
            units=str(values["units"]),
            montage=str(values.get("montage", "standard_1020")),
            resample_rate=int(values.get("resample_rate", 256)),
            filter_low_hz=float(values.get("filter_low_hz", 1.0)),
            filter_high_hz=float(values.get("filter_high_hz", 40.0)),
            power_line_hz=float(values.get("power_line_hz", 50.0)),
            window_seconds=float(values.get("window_seconds", 4.0)),
        )
    return profiles


def nearest_channel(source_names: Sequence[str], requested: str) -> tuple[str, bool]:
    """Return an exact or nearest montage channel, reporting whether a substitution occurred."""
    montage = mne.channels.make_standard_montage("standard_1020")
    positions = montage.get_positions()["ch_pos"]
    if requested in positions:
        exact = [name for name in source_names if name.upper() == requested.upper()]
        if exact:
            return exact[0], False
    if requested not in positions:
        raise ValueError(f"Requested channel {requested!r} has no standard-10-05 position")
    target = positions[requested]
    candidates: list[tuple[float, str]] = []
    for name in source_names:
        if name in positions:
            distance = float(((positions[name] - target) ** 2).sum() ** 0.5)
            candidates.append((distance, name))
    if not candidates:
        raise ValueError(f"No positioned source channel is available for {requested!r}")
    _, nearest = min(candidates)
    return nearest, nearest.upper() != requested.upper()


def select_profile_channels(
    raw: mne.io.BaseRaw,
    profile: DeviceProfile,
) -> tuple[mne.io.BaseRaw, dict[str, str]]:
    """Subset a Raw to a profile and record all nearest-electrode substitutions."""
    if not profile.channel_names:
        montage = mne.channels.make_standard_montage(profile.montage)
        subset = raw.copy()
        subset.set_montage(montage, on_missing="warn")
        return subset, {}
    substitutions: dict[str, str] = {}
    selected: list[str] = []
    for requested in profile.channel_names:
        try:
            source_name, substituted = nearest_channel(raw.ch_names, requested)
        except ValueError as exc:
            raise ValueError(f"Cannot select {profile.name}: {exc}") from exc
        if source_name not in raw.ch_names:
            continue
        if source_name not in selected:
            selected.append(source_name)
        substitutions[requested] = source_name
    subset = raw.copy().pick(selected)
    montage = mne.channels.make_standard_montage(profile.montage)
    subset.set_montage(montage, on_missing="warn")
    return subset, substitutions
