"""Small signal-processing and array helpers shared by datasets and models."""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

# Use this module's logger so skipped-channel warnings follow project logging settings.
logger = logging.getLogger(__name__)


def bandpass(X: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the last axis (time)."""
    nyq = fs / 2.0  # Digital filter cutoffs are expressed relative to Nyquist.
    hi = min(hi, 0.95 * nyq)  # stay safely below Nyquist
    # scipy expects normalized cutoffs here; SOS form is more numerically stable.
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    # Forward-backward filtering removes phase shift and operates over time samples.
    return sosfiltfilt(sos, X, axis=-1)


def filter_bank_bands(freqs: np.ndarray, fs: float, n_bands: int) -> List[Tuple[float, float]]:
    """Sub-bands for filter-bank methods: band k starts near the k-th harmonic
    of the lowest stimulus frequency and all bands end at 0.45 * fs."""
    fmin = float(np.min(freqs))  # The lowest target determines every band's lower edge.
    hi = 0.45 * fs  # Leave a margin below Nyquist for stable filtering.
    bands = []  # Store only bands wide enough to be useful.
    for k in range(1, n_bands + 1):  # Build one progressively higher-pass band per index.
        # Raise each band's lower edge toward the next harmonic of the lowest target.
        lo = max(3.0, k * fmin - 1.0)
        # Ignore bands too narrow to provide a useful passband.
        if lo < hi - 2:
            # All bands share the same upper edge; higher bands progressively remove low frequencies.
            bands.append((lo, hi))
    # Keep downstream filter-bank code usable when the requested bands all collapsed.
    return bands or [(max(3.0, fmin - 1.0), hi)]


def crop_window(X: np.ndarray, fs: float, win_s: float, latency_s: float) -> Optional[np.ndarray]:
    """Cut ``win_s`` seconds starting ``latency_s`` after the epoch start.

    Returns None when the epoch is too short for the requested window.
    """
    # Convert the requested onset delay and duration from seconds to sample indices.
    start = int(round(latency_s * fs))
    stop = start + int(round(win_s * fs))
    if stop > X.shape[-1]:
        # The requested segment extends past the available epoch.
        return None
    # Ellipses keep all leading dimensions (such as trials and channels) intact.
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
    n_total = len(freqs)  # Class labels are assumed to index this frequency array.
    if k is not None and k < 1:
        raise ValueError("number of target classes must be positive")
    if k is None or k >= n_total:
        # No class reduction is needed; every trial remains in the output.
        return np.arange(len(y)), y, freqs
    # Choose evenly spaced frequency indices so a smaller class set spans the range.
    keep = np.unique(np.round(np.linspace(0, n_total - 1, k)).astype(int))
    mask = np.isin(y, keep)  # Mark trials whose labels refer to selected frequencies.
    # The selected original class IDs may have gaps; map them to 0..k-1.
    remap = {old: new for new, old in enumerate(keep)}
    # Return original trial positions, compact labels, and their matching frequencies.
    return np.where(mask)[0], np.array([remap[v] for v in y[mask]], dtype=int), freqs[keep]


def pick_channels(ch_names: Sequence[str], wanted: Sequence[str]) -> Tuple[List[int], List[str]]:
    """Indices (and names) of the wanted channels present in ``ch_names``.

    Matching ignores case. Missing channels are logged and skipped; if none are
    found a ValueError is raised.
    """
    # Normalize only for matching; return the dataset's original channel names.
    lookup = {c.lower(): i for i, c in enumerate(ch_names)}
    # Preserve the caller's requested order among channels that are available.
    idx = [lookup[w.lower()] for w in wanted if w.lower() in lookup]
    # Report unavailable channels rather than silently pretending the full set was used.
    missing = [w for w in wanted if w.lower() not in lookup]
    if missing:
        logger.warning("channels not in dataset, skipped: %s", missing)
    if not idx:
        # An empty selection cannot be passed to downstream EEG models.
        raise ValueError("none of the requested channels exist in this dataset")
    # Return both indices for array slicing and matching original names for metadata.
    return idx, [ch_names[i] for i in idx]
