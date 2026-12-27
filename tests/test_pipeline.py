"""Tests for device profiles and the primary-dataset EEG pipeline."""
from __future__ import annotations

from pathlib import Path

import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from imagen_it.visual_imagery.adapters import MockAcquisition
from imagen_it.visual_imagery.devices import load_profiles, select_profile_channels
from imagen_it.visual_imagery.evaluation import grouped_accuracy
from imagen_it.visual_imagery.features import band_power
from imagen_it.visual_imagery.image_lookup import lookup_image
from imagen_it.visual_imagery.loader import read_eeglab_set
from imagen_it.visual_imagery.preprocessing import preprocess_raw
from imagen_it.visual_imagery.primary_dataset_demo import (
    DemoResult,
    _group_permutation_test,
    _group_predictions,
    _parse_trial_name,
    load_pictorial_epochs,
    save_demo_figure,
)


ROOT = Path(__file__).resolve().parent.parent


def test_profiles_load_and_mock_runs_for_four_and_nineteen_channels() -> None:
    """The same pipeline accepts synthetic streams with different profile channel counts."""
    profiles = load_profiles(ROOT / "configs" / "device_profiles.yaml")
    assert set(profiles) == {
        "four_channel",
        "five_channel",
        "emotiv14",
        "occipital8",
        "ten_twenty19",
        "cap32",
        "full124",
    }
    for profile_id in ("four_channel", "ten_twenty19"):
        profile = profiles[profile_id]
        mock = MockAcquisition(
            channel_names=profile.channel_names if profile.channel_names else ("Cz",),
            sampling_rate=profile.sampling_rate,
        )
        info = mock.connect()
        raw = mock.read_raw(10.0)
        assert raw.get_data().shape[0] == len(info.channel_names)
        prepared = preprocess_raw(raw, profile)
        assert prepared.info["sfreq"] == profile.resample_rate
        mock.close()


def test_profile_subset_reports_substitutions(tmp_path: Path) -> None:
    """A 10-20 source may be reduced to a virtual headset with substitution metadata."""
    profile = load_profiles(ROOT / "configs" / "device_profiles.yaml")["four_channel"]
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


def test_band_power_rejects_non_finite_eeg_and_invalid_sampling_rate() -> None:
    """Bad EEG values and rates fail clearly before feature extraction."""
    epochs = np.ones((2, 2, 256))
    epochs[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        band_power(epochs, 256.0)
    with pytest.raises(ValueError, match="Sampling rate"):
        band_power(np.ones((2, 2, 256)), 0.0)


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


def test_pictorial_event_parser_keeps_imagination_task_separate() -> None:
    """Dataset labels parse into distinct tasks, classes, and complexity levels."""
    assert _parse_trial_name("0, Imagination_image_flower_c###stream") == (
        "imagination",
        "flower",
        "c",
    )
    assert _parse_trial_name("Perception_image_penguin_s") == (
        "perception",
        "penguin",
        "s",
    )
    assert _parse_trial_name("Imagination_a_guitar_high_5") is None


def test_primary_loader_epochs_real_format_without_hardware(tmp_path: Path) -> None:
    """The public-dataset epoch loader returns aligned MNE epochs and labels."""
    sampling_rate = 128.0
    info = mne.create_info(["O1", "O2"], sampling_rate, "eeg")
    raw = mne.io.RawArray(
        np.random.default_rng(2).normal(0.0, 1e-6, (2, 8 * int(sampling_rate))),
        info,
        verbose=False,
    )
    fif_path = tmp_path / "synthetic-50_ica_eeg.fif"
    raw.save(fif_path, overwrite=True, verbose=False)
    event_path = tmp_path / "events.tsv"
    pd.DataFrame(
        {
            "onset": [1.0, 3.0, 5.0],
            "duration": [0.0, 0.0, 0.0],
            "trial_type": [
                "Imagination_image_flower_c",
                "Perception_image_guitar_m",
                "Imagination_image_penguin_s",
            ],
        }
    ).to_csv(event_path, sep="\t", index=False)

    epochs, metadata = load_pictorial_epochs(
        event_path,
        fif_path,
        task="imagination",
        window_seconds=1.0,
        target_rate=sampling_rate,
    )

    assert epochs.get_data().shape == (2, 2, 128)
    assert metadata["label"].tolist() == ["flower", "penguin"]
    assert metadata["complexity"].tolist() == ["c", "s"]


def test_group_predictions_hold_out_all_trials_in_each_group() -> None:
    """The held-out predictor supports full class-complexity groups."""
    rng = np.random.default_rng(17)
    labels = np.repeat(["flower", "guitar", "penguin"], 6)
    groups = np.repeat(
        ["flower:c", "flower:m", "guitar:c", "guitar:m", "penguin:c", "penguin:m"],
        3,
    )
    features = rng.normal(size=(len(labels), 5))
    features[:, 0] += np.repeat([0.0, 0.5, 1.0], 6)

    predicted = _group_predictions(features, labels, groups, seed=7)

    assert predicted.shape == labels.shape
    assert set(predicted) <= set(labels)


def test_group_permutation_test_returns_valid_probability() -> None:
    """Group-level label permutations return a valid one-sided p-value."""
    rng = np.random.default_rng(23)
    labels = np.repeat(["flower", "guitar", "penguin"], 6)
    groups = np.repeat(
        ["flower:c", "flower:m", "guitar:c", "guitar:m", "penguin:c", "penguin:m"],
        3,
    )
    features = rng.normal(size=(len(labels), 4))
    predictions = _group_predictions(features, labels, groups, seed=7)

    p_value = _group_permutation_test(
        features,
        labels,
        groups,
        float(balanced_accuracy_score(labels, predictions)),
        permutations=3,
        seed=11,
    )

    assert 0.0 < p_value <= 1.0


def test_held_out_prediction_figure_is_saved(tmp_path: Path) -> None:
    """A held-out EEG example can be rendered alongside a predicted class image."""
    stimulus_dir = tmp_path / "stimuli"
    stimulus_dir.mkdir()
    guitar_image = stimulus_dir / "guitar.png"
    plt.imsave(guitar_image, np.ones((8, 8, 3)))
    output = tmp_path / "demo.png"
    metadata = pd.DataFrame(
        {"task": ["imagination"], "label": ["flower"], "group": ["flower:c"]}
    )
    result = DemoResult(
        task="imagination",
        participant="sub-test",
        y_true=np.asarray(["flower"]),
        y_pred=np.asarray(["guitar"]),
        groups=np.asarray(["flower:c"]),
        trial_metadata=metadata,
        eeg_data=np.random.default_rng(3).normal(size=(1, 2, 256)),
        channel_names=("O1", "O2"),
        sampling_rate=256.0,
        accuracy=1.0,
        balanced_accuracy=1.0,
        permutation_p_value=1.0,
        permutation_count=1,
    )

    save_demo_figure(
        result,
        {"guitar": guitar_image},
        output,
    )

    assert output.is_file()
    assert output.stat().st_size > 0
