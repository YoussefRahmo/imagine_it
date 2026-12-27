"""Participant-level split helpers for development and confirmatory studies."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def canonical_participant_id(value: str) -> str:
    """Normalize participant IDs to the dataset's OpenNeuro folder naming."""
    prefix, separator, number = value.partition("-")
    if prefix != "sub" or not separator or not number.isdigit():
        raise ValueError(f"Invalid BIDS participant ID: {value!r}")
    numeric_id = int(number)
    width = 3 if numeric_id >= 10 else 2
    return f"sub-{numeric_id:0{width}d}"


def split_participants(
    participant_ids: Sequence[str],
    *,
    seed: int,
    development_fraction: float = 1.0 / 3.0,
    previously_explored: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Create disjoint deterministic participant splits, reserving explored IDs for development."""
    normalized = tuple(canonical_participant_id(value) for value in participant_ids)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Participant IDs must be unique after BIDS normalization")
    if not 0.0 < development_fraction < 1.0:
        raise ValueError("Development fraction must be strictly between zero and one")

    reserved = tuple(canonical_participant_id(value) for value in previously_explored)
    if len(set(reserved)) != len(reserved):
        raise ValueError("Previously explored participant IDs must be unique")
    unknown_reserved = set(reserved).difference(normalized)
    if unknown_reserved:
        raise ValueError(
            "Previously explored IDs are absent from participants.tsv: "
            + ", ".join(sorted(unknown_reserved))
        )

    development_count = max(1, round(len(normalized) * development_fraction))
    if len(reserved) > development_count:
        raise ValueError("Previously explored IDs exceed the development-set size")
    remaining = sorted(set(normalized).difference(reserved))
    additional_count = development_count - len(reserved)
    rng = np.random.default_rng(seed)
    if additional_count:
        selected = rng.choice(remaining, size=additional_count, replace=False).tolist()
    else:
        selected = []
    development = tuple(sorted((*reserved, *selected)))
    confirmatory = tuple(sorted(set(normalized).difference(development)))
    return development, confirmatory
