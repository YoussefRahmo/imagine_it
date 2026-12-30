"""Small-sample EEG feature extractors."""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid


def band_power(
    epochs: np.ndarray,
    sampling_rate: float,
    bands: tuple[tuple[str, float, float], ...] = (
        ("delta", 1.0, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
    ),
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute log band power for every epoch and channel."""
    if epochs.ndim != 3 or not all(epochs.shape):
        raise ValueError("Epoch array must have shape (trials, channels, samples)")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be finite and greater than zero")
    if not np.isfinite(epochs).all():
        raise ValueError("Epoch array contains non-finite EEG values")
    from numpy.fft import rfft, rfftfreq

    trial_count, channel_count, sample_count = epochs.shape
    frequencies = rfftfreq(sample_count, d=1.0 / sampling_rate)
    spectrum = np.abs(rfft(epochs, axis=-1)) ** 2
    features: list[np.ndarray] = []
    names: list[str] = []
    for band_name, low_hz, high_hz in bands:
        mask = (frequencies >= low_hz) & (frequencies <= high_hz)
        if not mask.any():
            raise ValueError(f"No frequency bins in band {band_name}")
        power = trapezoid(spectrum[..., mask], frequencies[mask], axis=-1)
        features.append(np.log(np.maximum(power, np.finfo(float).eps)))
        names.extend(f"{band_name}_ch{index}" for index in range(channel_count))
    result = np.concatenate([feature.reshape(trial_count, channel_count) for feature in features], axis=1)
    return result, tuple(names)
