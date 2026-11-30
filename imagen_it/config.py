"""Central configuration for the imagen it SSVEP benchmark.

Everything a user might want to change lives in the :class:`Config` dataclass,
so the rest of the code never needs editing for a normal experiment.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# The 14 electrodes of the legacy Emotiv EPOC (10-20 names).
# Only O1 and O2 sit over the visual cortex, which is the main hardware limit.
EPOC14: List[str] = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
]

# Every model name the benchmark knows. CSP_LDA is common spatial patterns +
# linear discriminant analysis; EEGNet is a small CNN that needs PyTorch.
ALL_MODELS: List[str] = ["CCA", "FBCCA", "TRCA", "FBTRCA", "Riemann", "CSP_LDA", "EEGNet"]


def torch_available() -> bool:
    """True if PyTorch is installed (EEGNet cannot run without it)."""
    return importlib.util.find_spec("torch") is not None


def default_models() -> List[str]:
    """Models run by default: all of them, except EEGNet when PyTorch is missing."""
    return [m for m in ALL_MODELS if m != "EEGNet" or torch_available()]


def _default_datasets() -> List[str]:
    """Default dataset list: the simulated one, so a first run needs no download."""
    return ["SYNTHETIC"]


def _default_windows() -> List[float]:
    """Default analysis window lengths in seconds."""
    return [1.0, 2.0, 3.0]


def _default_n_classes() -> List[Optional[int]]:
    """Default number-of-targets list: None means 'all targets in the dataset'."""
    return [None]


def _default_epoc_channel_sets() -> List[str]:
    """Channel sets the EPOC can really provide (these count in the recommendation)."""
    return ["EPOC_posterior_4", "EPOC_all_14"]


def _default_channel_sets() -> Dict[str, List[str]]:
    """Channel subsets to compare. Names are matched case-insensitively and
    channels missing from a dataset are skipped with a warning."""
    return {
        "EPOC_posterior_4": ["O1", "O2", "P7", "P8"],  # realistic best case for the EPOC
        "EPOC_all_14": list(EPOC14),                   # everything the headset has
        "Optimistic_8": ["Oz", "O1", "O2", "POz", "PO3", "PO4", "PO7", "PO8"],  # original proposal
    }


def _default_dataset_weights() -> Dict[str, float]:
    """How much each dataset counts when recommending a model.

    Datasets closest to our real hardware get a higher weight. Any dataset not
    listed here gets weight 1.0.
    """
    return {"MAMEM3": 2.0, "OurEPOC": 3.0}


@dataclass
class Config:
    """All settings for one benchmark run."""

    # --- what to run ---------------------------------------------------------
    datasets: List[str] = field(default_factory=_default_datasets)
    models: List[str] = field(default_factory=default_models)
    channel_sets: Dict[str, List[str]] = field(default_factory=_default_channel_sets)
    n_subjects: int = 3                      # subjects loaded per dataset (keep small at first)
    windows_s: List[float] = field(default_factory=_default_windows)  # analysis window lengths
    n_classes_list: List[Optional[int]] = field(default_factory=_default_n_classes)  # None = all targets

    # --- signal / evaluation details ----------------------------------------
    fs: int = 128             # resample rate; the legacy EPOC streams at 128 Hz
    latency_s: float = 0.14   # visual latency skipped after stimulus onset
    gaze_s: float = 0.5       # gaze-shift time added when computing ITR
    cv_folds: int = 5         # within-subject stratified k-fold
    seed: int = 0
    eegnet_epochs: int = 60

    # --- recommendation ------------------------------------------------------
    min_acc: float = 0.70     # accuracy below this is considered unusable for a real user
    dataset_weights: Dict[str, float] = field(default_factory=_default_dataset_weights)
    # Only channel sets the EPOC can actually provide count towards the recommendation.
    epoc_channel_sets: List[str] = field(default_factory=_default_epoc_channel_sets)

    # --- output --------------------------------------------------------------
    out_dir: str = "results"
