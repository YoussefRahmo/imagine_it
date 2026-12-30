"""Profile-driven preprocessing for standardized MNE Raw and Epochs objects."""
from __future__ import annotations

import mne

from .devices import DeviceProfile


def preprocess_raw(raw: mne.io.BaseRaw, profile: DeviceProfile) -> mne.io.BaseRaw:
    """Resample, filter, and reference Raw data using profile settings."""
    prepared = raw.copy().resample(profile.resample_rate, verbose=False)
    prepared.filter(
        profile.filter_low_hz,
        profile.filter_high_hz,
        method="fir",
        fir_design="firwin",
        verbose=False,
    )
    if profile.power_line_hz > 0:
        prepared.notch_filter(profile.power_line_hz, verbose=False)
    if profile.reference == "average":
        eeg_names = [name for name in prepared.ch_names if prepared.get_channel_types([name])[0] == "eeg"]
        if len(eeg_names) >= 2:
            prepared.set_eeg_reference("average", verbose=False)
        else:
            prepared.set_eeg_reference("REST", verbose=False)
    elif profile.reference.lower() not in {"none", "n/a"}:
        prepared.set_eeg_reference([profile.reference], verbose=False)
    return prepared
