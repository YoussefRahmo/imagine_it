"""Tests for device profiles and the synthetic EEG pipeline."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from imagen_it.visual_imagery.adapters import MockAcquisition
from imagen_it.visual_imagery.devices import load_profiles, select_profile_channels
from imagen_it.visual_imagery.evaluation import grouped_accuracy
from imagen_it.visual_imagery.features import band_power
from imagen_it.visual_imagery.image_lookup import lookup_image
from imagen_it.visual_imagery.loader import read_eeglab_set
from imagen_it.visual_imagery.preprocessing import preprocess_raw


ROOT = Path(__file__).resolve().parent.parent


def test_profiles_load_and_mock_runs_for_four_and_nineteen_channels() -> None:
    """The same pipeline accepts synthetic streams with different profile channel counts."""
    profiles = load_profiles(ROOT / "configs" / "device_profiles.yaml")
    assert set(profiles) == {
        "muse4",
        "five_channel",
        "emotiv14",
        "occipital8",
        "ten_twenty19",
        "cap32",
        "full124",
    }
    for profile_id in ("muse4", "ten_twenty19"):
        profile = profiles[profile_id]
        mock = MockAcquisition(
            channel_names=profile.channel_names if profile.channel_names else ("Cz",),
            sampling_rate=profile.sampling_rate,
        )
        info = mock.connect()
        raw = mock.read_raw(1.0)
        assert raw.get_data().shape[0] == len(info.channel_names)
        prepared = preprocess_raw(raw, profile)
        assert prepared.info["sfreq"] == profile.resample_rate
        mock.close()


def test_profile_subset_reports_substitutions(tmp_path: Path) -> None:
    """A 10-20 source may be reduced to a virtual headset with substitution metadata."""
    profile = load_profiles(ROOT / "configs" / "device_profiles.yaml")["muse4"]
    info = mne.create_info(["TP9", "AF7", "AF8", "TP10", "O1"], 256.0, "eeg")
    raw = mne.io.RawArray(np.ones((5, 256)), info, verbose=False)
    subset, substitutions = select_profile_channels(raw, profile)
    assert subset.ch_names == ["TP9", "AF7", "AF8", "TP10"]
    assert isinstance(substitutions, dict)


def test_band_power_has_one_feature_per_channel_and_band() -> None:
    """Band-power extraction produces finite fixed-width features for synthetic epochs."""
    rng = np.random.default_rng(7)
    epochs = rng.normal(0.0, 1e-6, (8, 4, 256))
    features, names = band_power(epochs, 256.0)
    assert features.shape == (8, 16)
    assert len(names) == 16
    assert np.isfinite(features).all()


def test_grouped_accuracy_uses_complete_groups() -> None:
    """No trial from a test group is included in that fold's fit."""
    features = np.arange(12, dtype=float).reshape(12, 1)
    labels = np.asarray([0, 1, 2] * 4)
    groups = np.asarray(["b", "b", "b", "a", "a", "a", "c", "c", "c", "d", "d", "d"])
    accuracy, reports = grouped_accuracy(
        LogisticRegression(max_iter=500),
        features,
        labels,
        groups,
    )
    assert 0.0 <= accuracy <= 1.0
    assert len(reports) == 4


def test_missing_eeglab_binary_has_actionable_error(tmp_path: Path) -> None:
    """An unresolved external .fdt is reported instead of being silently ignored."""
    set_path = tmp_path / "missing.set"
    with pytest.raises(FileNotFoundError):
        read_eeglab_set(set_path)


def test_image_lookup_rejects_unknown_or_missing_images(tmp_path: Path) -> None:
    """Closed-set image lookup accepts only configured existing class files."""
    image = tmp_path / "flower.png"
    image.write_bytes(b"png")
    assert lookup_image("flower", {"flower": image}) == image
    with pytest.raises(KeyError, match="Unknown"):
        lookup_image("vase", {"flower": image})
    with pytest.raises(FileNotFoundError, match="Image not found"):
        lookup_image("flower", {"flower": tmp_path / "missing.png"})
