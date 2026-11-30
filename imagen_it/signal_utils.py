"""Small signal-processing and array helpers shared by datasets and models."""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

logger = logging.getLogger(__name__)


def bandpass(X: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the last axis (time)."""
    nyq = fs / 2.0
    hi = min(hi, 0.95 * nyq)  # stay safely below Nyquist
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def filter_bank_bands(freqs: np.ndarray, fs: float, n_bands: int) -> List[Tuple[float, float]]:
    """Sub-bands for filter-bank methods: band k starts near the k-th harmonic
    of the lowest stimulus frequency and all bands end at 0.45 * fs."""
    fmin = float(np.min(freqs))
    hi = 0.45 * fs
    bands = []
    for k in range(1, n_bands + 1):
        lo = max(3.0, k * fmin - 1.0)
        if lo < hi - 2:
            bands.append((lo, hi))
    return bands or [(max(3.0, fmin - 1.0), hi)]


def crop_window(X: np.ndarray, fs: float, win_s: float, latency_s: float) -> Optional[np.ndarray]:
    """Cut ``win_s`` seconds starting ``latency_s`` after the epoch start.

    Returns None when the epoch is too short for the requested window.
    """
    start = int(round(latency_s * fs))
    stop = start + int(round(win_s * fs))
    if stop > X.shape[-1]:
        return None
    return X[..., start:stop]


def subset_classes(
    y: np.ndarray, freqs: np.ndarray, k: Optional[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep ``k`` targets spread evenly across the frequency range.

    Returns
    -------
    (trial_indices, remapped_labels, kept_frequencies)
    ``k=None`` (or k >= number of classes) keeps everything.
    """
    n_total = len(freqs)
    if k is None or k >= n_total:
        return np.arange(len(y)), y, freqs
    keep = np.unique(np.round(np.linspace(0, n_total - 1, k)).astype(int))
    mask = np.isin(y, keep)
    remap = {old: new for new, old in enumerate(keep)}
    return np.where(mask)[0], np.array([remap[v] for v in y[mask]]), freqs[keep]


def pick_channels(ch_names: Sequence[str], wanted: Sequence[str]) -> Tuple[List[int], List[str]]:
    """Indices (and names) of the wanted channels present in ``ch_names``.

    Matching ignores case. Missing channels are logged and skipped; if none are
    found a ValueError is raised.
    """
    lookup = {c.lower(): i for i, c in enumerate(ch_names)}
    idx = [lookup[w.lower()] for w in wanted if w.lower() in lookup]
    missing = [w for w in wanted if w.lower() not in lookup]
    if missing:
        logger.warning("channels not in dataset, skipped: %s", missing)
    if not idx:
        raise ValueError("none of the requested channels exist in this dataset")
    return idx, [ch_names[i] for i in idx]
