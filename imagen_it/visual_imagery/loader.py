"""MNE-based loaders for public EEG datasets and local recordings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mne
import numpy as np
import pandas as pd
import re


@dataclass(frozen=True)
class TrialMetadata:
    """Describe one trial and the scientific grouping keys that must not be split."""

    participant: str
    session: str
    block: str
    task: str
    picture_id: str
    complexity: str
    label: str
    onset_seconds: float


@dataclass(frozen=True)
class TrialDataset:
    """Hold epochs and matching metadata for an internal analysis pipeline."""

    epochs: mne.Epochs
    metadata: tuple[TrialMetadata, ...]


def read_bids_events(event_path: Path) -> pd.DataFrame:
    """Read one BIDS events.tsv file and verify required timing columns."""
    events = pd.read_csv(event_path, sep="\t")
    required = {"onset", "duration", "trial_type"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Events file is missing columns: {', '.join(sorted(missing))}")
    return events


def summarize_events(event_path: Path) -> dict[str, object]:
    """Summarize real event names, counts, and pictorial perception/imagination pairs."""
    events = read_bids_events(event_path)
    def clean_name(value: object) -> str:
        """Remove BIDS row prefixes and stream suffixes to expose the event label."""
        name = str(value)
        name = re.sub(r"^[^,]*,\s*", "", name)
        name = re.sub(r"###.*$", "", name)
        return name

    events = events.assign(clean_name=events["trial_type"].map(clean_name))
    names = tuple(sorted(str(value) for value in events["clean_name"].unique()))
    counts = events["clean_name"].value_counts().sort_index().to_dict()
    pictorial = events[
        events["clean_name"].astype(str).str.contains("image", case=False, na=False)
    ].copy()
    pairs: list[dict[str, object]] = []
    for _, row in pictorial.iterrows():
        name = str(row["clean_name"])
        if name.startswith("Perception"):
            expected_prefix = name.replace("Perception", "Imagination", 1)
            later = pictorial[
                (pictorial["onset"] > float(row["onset"]))
                & pictorial["clean_name"].astype(str).str.startswith("Imagination")
            ]
            candidates = later[later["clean_name"].astype(str).str.startswith(expected_prefix)]
            if len(candidates):
                imag = candidates.iloc[0]
                pairs.append(
                    {
                        "perception_onset": float(row["onset"]),
                        "imagination_onset": float(imag["onset"]),
                        "gap_seconds": float(imag["onset"] - row["onset"]),
                        "perception_name": name,
                        "imagination_name": str(imag["clean_name"]),
                    }
                )
    return {"event_names": names, "event_counts": counts, "pictorial_pairs": pairs}


def read_eeglab_set(set_path: Path) -> mne.io.BaseRaw:
    """Load an EEGLAB .set and report missing .fdt data explicitly."""
    set_path = Path(set_path)
    if not set_path.exists():
        raise FileNotFoundError(f"EEGLAB file not found: {set_path}")
    try:
        return mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{set_path.name} references external EEG data that is missing from the downloaded snapshot"
        ) from exc
