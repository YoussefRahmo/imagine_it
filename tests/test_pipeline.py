"""Tests for device profiles and the primary-dataset EEG pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from imagen_it.visual_imagery import development_diagnostics, time_domain_analysis
from imagen_it.visual_imagery import response_window_analysis
from imagen_it.visual_imagery.adapters import MockAcquisition
from imagen_it.visual_imagery.devices import load_profiles, select_profile_channels
from imagen_it.visual_imagery.development_diagnostics import (
    evaluate_v2_sanity_gate,
    _inferred_task_duration,
    _parse_annotated_task,
    _read_event_table,
    _timeline_rows,
)
from imagen_it.visual_imagery.response_window_analysis import (
    _group_cluster_test,
    _mean_response,
    _permutation_band,
    time_resolved_binary_control,
    time_resolved_category_curve,
)
from imagen_it.visual_imagery.evaluation import (
    _time_block_splits,
    balanced_contiguous_splits,
    balanced_training_indices,
    grouped_accuracy,
    nested_contiguous_splits,
)
from imagen_it.visual_imagery.features import band_power
from imagen_it.visual_imagery.image_lookup import lookup_image
from imagen_it.visual_imagery.loader import read_eeglab_set
from imagen_it.visual_imagery.preprocessing import preprocess_raw
from imagen_it.visual_imagery.task_control import contiguous_pair_splits
from imagen_it.visual_imagery.stage0_diagnostics import _sample_onset_alignment
from imagen_it.visual_imagery.participants import (
    canonical_participant_id,
    split_participants,
)
from imagen_it.visual_imagery.locking import require_analysis_plan_lock
from imagen_it.visual_imagery.primary_dataset_demo import (
    DemoResult,
    _group_permutation_test,
    _group_predictions,
    _balanced_block_permutation_test,
    _balanced_block_predictions,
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


def test_diagnostic_event_parser_infers_all_modality_durations() -> None:
    """Timeline diagnostics recognize image, orthographic, and auditory event durations."""
    pictorial = _parse_annotated_task("0, Imagination_image_flower_c###stream")
    orthographic = _parse_annotated_task("0, Perception_t_guitar_4###stream")
    auditory = _parse_annotated_task("0, Perception_a_penguin_high_2###stream")
    auditory_without_separator = _parse_annotated_task(
        "0, Perceptiona_flower_normal_10###stream"
    )

    assert pictorial == {
        "task": "imagination",
        "modality": "image",
        "label": "flower",
    }
    assert _inferred_task_duration(pictorial) == 4.0
    assert _inferred_task_duration(orthographic) == 3.0
    assert _inferred_task_duration(auditory) == 2.0
    assert auditory_without_separator == {
        "task": "perception",
        "modality": "audio",
        "label": "flower",
    }
    assert _inferred_task_duration(None) is None


def test_timeline_skips_rest_marker_to_find_last_task_end(tmp_path: Path) -> None:
    """A rest marker does not hide the previous task interval from timeline checks."""
    event_path = tmp_path / "events.tsv"
    pd.DataFrame(
        {
            "onset": [0.0, 3.0, 7.1, 8.0],
            "duration": [0.0, 0.0, 0.0, 0.0],
            "trial_type": [
                "0, Perception_image_flower_c###stream",
                "0, Imagination_image_guitar_c###stream",
                "0, end_baseline###stream",
                "0, Perception_image_penguin_s###stream",
            ],
        }
    ).to_csv(event_path, sep="\t", index=False)
    cache = SimpleNamespace(
        participant="sub-01",
        session="ses-01",
        perception_onsets=np.asarray([0.0, 8.0]),
        perception_labels=np.asarray(["flower", "penguin"]),
        perception_complexity=np.asarray(["c", "s"]),
    )

    timeline = _timeline_rows(_read_event_table(event_path), cache)

    assert timeline[1]["immediate_previous_event"] == "end_baseline"
    assert timeline[1]["previous_task_event"] == "Imagination_image_guitar_c"
    assert timeline[1]["previous_task_class"] == "guitar"
    assert timeline[1]["gap_from_previous_task_end_seconds"] == 1.0
    assert timeline[1]["immediate_previous_task_end_gap_seconds"] is None
    assert timeline[1]["baseline_overlaps_previous_task"] is False
    assert len(json.loads(timeline[1]["preceding_annotated_events_within_6s"])) == 2


def test_stage0_checks_event_sample_onset_alignment(tmp_path: Path) -> None:
    """The data audit reports sample/onset alignment against the EEG sample rate."""
    sidecar = tmp_path / "sub-01_task-experiment_eeg.json"
    sidecar.write_text(
        json.dumps({"SamplingFrequency": 1024.0}),
        encoding="utf-8",
    )
    events = pd.DataFrame(
        {
            "onset": [1.0, 2.5],
            "sample": [1024, 2560],
        }
    )

    result = _sample_onset_alignment(events, tmp_path / "events.tsv")

    assert result["status"] == "checked"
    assert result["event_rows_checked"] == 2
    assert result["exact_match_rows"] == 2
    assert result["max_absolute_difference_samples"] == 0.0


def test_participant_split_is_deterministic_disjoint_and_keeps_sessions_together() -> None:
    """Participant identity, not session rows, determines the fixed data split."""
    participant_ids = [
        "sub-03",
        "sub-08",
        "sub-10",
        "sub-11",
        "sub-12",
        "sub-13",
        "sub-14",
        "sub-15",
        "sub-16",
        "sub-17",
        "sub-18",
        "sub-19",
    ]
    development, confirmatory = split_participants(
        participant_ids,
        seed=42,
        previously_explored=("sub-03", "sub-15"),
    )
    manifest = json.loads(
        (ROOT / "configs" / "participant_split.json").read_text(encoding="utf-8")
    )

    assert development == ("sub-010", "sub-015", "sub-018", "sub-03")
    assert set(development) == set(manifest["development"])
    assert set(confirmatory) == set(manifest["confirmatory"])
    assert len(development) == 4
    assert len(confirmatory) == 8
    assert set(development).isdisjoint(confirmatory)
    assert set(development) | set(confirmatory) == {
        canonical_participant_id(participant)
        for participant in participant_ids
    }
    session_rows = [
        ("sub-15", "ses-01"),
        ("sub-15", "ses-02"),
    ]
    session_assignments = {
        (
            "development"
            if canonical_participant_id(participant) in development
            else "confirmatory"
        )
        for participant, _ in session_rows
    }
    assert len(session_assignments) == 1


def test_confirmatory_lock_requires_committed_tagged_plan(tmp_path: Path) -> None:
    """Confirmatory access needs a locked plan committed unchanged at its tag."""
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    plan_path = docs / "analysis_plan_locked_v2.md"
    plan_path.write_text("**Status:** LOCKED\nFixed rules.\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="tag .* is missing"):
        require_analysis_plan_lock(repo)

    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "add", "docs/analysis_plan_locked_v2.md"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "lock test plan",
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "tag", "analysis-plan-v2"],
        check=True,
    )

    require_analysis_plan_lock(repo)
    plan_path.write_text("**Status:** LOCKED\nChanged after tag.\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from its tagged version"):
        require_analysis_plan_lock(repo)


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
            "onset": [1.0, 3.0, 7.0],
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

    perception_epochs, perception_metadata = load_pictorial_epochs(
        event_path,
        fif_path,
        task="perception",
        target_rate=sampling_rate,
    )
    assert perception_epochs.get_data().shape == (1, 2, 3 * int(sampling_rate))
    assert perception_metadata["label"].tolist() == ["guitar"]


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


def test_contiguous_splits_balance_train_and_test_and_apply_temporal_gap() -> None:
    """Blocked folds balance classes and leave neighboring trials out of training."""
    rng = np.random.default_rng(31)
    labels = np.concatenate(
        [
            rng.permutation(np.repeat(["flower", "guitar", "penguin"], 5))
            for _ in range(6)
        ]
    )
    splits = balanced_contiguous_splits(
        labels,
        n_splits=5,
        min_test_per_class=5,
        gap_trials=5,
        seed=7,
    )

    assert len(splits) == 5
    all_test = []
    for train, test in splits:
        train_counts = np.unique(labels[train], return_counts=True)[1]
        test_counts = np.unique(labels[test], return_counts=True)[1]
        assert len(set(train_counts.tolist())) == 1
        assert len(set(test_counts.tolist())) == 1
        assert not np.intersect1d(train, test).size
        assert np.array_equal(test, np.arange(test.min(), test.max() + 1))
        gap = np.arange(max(0, test.min() - 5), min(len(labels), test.max() + 6))
        assert not np.intersect1d(train, gap).size
        all_test.extend(test.tolist())
    assert len(set(all_test)) == len(all_test)
    assert sorted(all_test) == list(range(len(labels)))


def test_contiguous_splits_balance_unequal_input_classes_deterministically() -> None:
    """Unequal classes are reproducibly downsampled before balanced blocking."""
    labels = np.asarray(
        ["flower", "guitar", "penguin"] * 20 + ["flower", "flower", "flower"]
    )
    first = balanced_contiguous_splits(
        labels, n_splits=3, min_test_per_class=3, gap_trials=1, seed=19
    )
    second = balanced_contiguous_splits(
        labels, n_splits=3, min_test_per_class=3, gap_trials=1, seed=19
    )

    assert len(first) == len(second)
    for (train_a, test_a), (train_b, test_b) in zip(first, second):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(test_a, test_b)
        assert len(set(np.unique(labels[train_a], return_counts=True)[1])) == 1
        assert len(set(np.unique(labels[test_a], return_counts=True)[1])) == 1


def test_nested_contiguous_splits_keep_all_inner_data_inside_outer_training() -> None:
    """Nested validation is contiguous, balanced, and isolated from outer tests."""
    rng = np.random.default_rng(83)
    labels = np.concatenate(
        [
            rng.permutation(np.repeat(["flower", "guitar", "penguin"], 10))
            for _ in range(9)
        ]
    )
    folds = nested_contiguous_splits(
        labels,
        outer_n_splits=3,
        outer_min_test_per_class=5,
        inner_n_splits=5,
        inner_min_test_per_class=2,
        gap_trials=5,
        seed=31,
    )

    outer_details = _time_block_splits(
        labels,
        n_splits=3,
        min_test_per_class=5,
        gap_trials=5,
        seed=31,
    )
    for outer_index, (outer_train, outer_test, inner_folds) in enumerate(folds):
        detail_train, detail_test, block_start, block_end = outer_details[outer_index]
        assert np.array_equal(outer_train, detail_train)
        assert np.array_equal(outer_test, detail_test)
        assert len(inner_folds) >= 2
        outer_gap = np.arange(
            max(0, block_start - 5),
            min(labels.size, block_end + 6),
        )
        assert np.setdiff1d(outer_test, np.arange(block_start, block_end + 1)).size == 0
        assert np.intersect1d(outer_train, outer_gap).size == 0
        inner_details = _time_block_splits(
            labels[outer_train],
            n_splits=5,
            min_test_per_class=2,
            gap_trials=5,
            seed=1031 + outer_index,
            original_indices=outer_train,
            allow_discontinuous_blocks=True,
        )
        assert len(inner_folds) == len(inner_details)
        for (inner_train, inner_test), (detail_inner_train, detail_inner_test, start, end) in zip(
            inner_folds, inner_details
        ):
            assert np.array_equal(inner_train, detail_inner_train)
            assert np.array_equal(inner_test, detail_inner_test)
            assert np.setdiff1d(inner_train, outer_train).size == 0
            assert np.setdiff1d(inner_test, outer_train).size == 0
            assert np.intersect1d(inner_train, outer_test).size == 0
            assert np.intersect1d(inner_test, outer_test).size == 0
            inner_gap = np.arange(max(0, start - 5), min(labels.size, end + 6))
            assert np.intersect1d(inner_train, inner_gap).size == 0
            assert np.setdiff1d(inner_test, np.arange(start, end + 1)).size == 0
            assert np.setdiff1d(np.arange(start, end + 1), outer_train).size == 0
            balanced_train = balanced_training_indices(
                labels,
                inner_train,
                seed=43 + outer_index,
            )
            repeated_train = balanced_training_indices(
                labels,
                inner_train,
                seed=43 + outer_index,
            )
            assert np.array_equal(balanced_train, repeated_train)
            train_counts = np.unique(labels[balanced_train], return_counts=True)[1]
            test_counts = np.unique(labels[inner_test], return_counts=True)[1]
            assert len(set(train_counts.tolist())) == 1
            assert len(set(test_counts.tolist())) == 1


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


def test_block_permutation_uses_the_fixed_balanced_split() -> None:
    """Within-window label shuffles produce a valid null summary on fixed folds."""
    rng = np.random.default_rng(41)
    labels = np.concatenate(
        [
            rng.permutation(np.repeat(["flower", "guitar", "penguin"], 5))
            for _ in range(6)
        ]
    )
    features = rng.normal(size=(labels.size, 5))
    splits = balanced_contiguous_splits(
        labels, n_splits=5, min_test_per_class=5, gap_trials=5, seed=7
    )
    test_indices, predictions = _balanced_block_predictions(
        features, labels, splits, seed=7
    )
    observed = balanced_accuracy_score(labels[test_indices], predictions)

    p_value, null_mean = _balanced_block_permutation_test(
        features,
        labels,
        splits,
        float(observed),
        permutations=5,
        seed=11,
    )

    assert 0.0 < p_value <= 1.0
    assert 0.0 <= null_mean <= 1.0


def test_task_control_splits_keep_pairs_together_and_respect_pair_gap() -> None:
    """Binary task-control folds hold out whole adjacent event pairs."""
    pair_count = 60
    splits = contiguous_pair_splits(pair_count, n_splits=5, gap_pairs=5)

    tested_pairs = []
    for train, test in splits:
        train_pairs = np.unique(train // 2)
        test_pairs = np.unique(test // 2)
        assert len(test) == 2 * len(test_pairs)
        expected_test = np.column_stack(
            (2 * test_pairs, 2 * test_pairs + 1)
        ).ravel()
        assert np.array_equal(test, expected_test)
        assert not np.intersect1d(train_pairs, test_pairs).size
        assert np.array_equal(test_pairs, np.arange(test_pairs.min(), test_pairs.max() + 1))
        gap = np.arange(max(0, test_pairs.min() - 5), min(pair_count, test_pairs.max() + 6))
        assert not np.intersect1d(train_pairs, gap).size
        tested_pairs.extend(test_pairs.tolist())
    assert sorted(tested_pairs) == list(range(pair_count))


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


def test_v2_sanity_gate_excludes_failed_sessions_and_requires_three_participants() -> None:
    """The v2 gate applies inclusive null bounds and the three-of-four rule."""
    sessions = {}
    participant_binary_scores = [0.85, 0.85, 0.851, 0.849]
    for index, binary_score in enumerate(participant_binary_scores):
        participant = f"sub-{index + 1:02d}"
        sessions[f"{participant}/ses-01"] = {
            "participant": participant,
            "session": "ses-01",
            "scores": {
                "baseline_vs_stimulus": {"balanced_accuracy": binary_score},
                "controls": {
                    "baseline_eeg_3class": {
                        "balanced_accuracy": 0.30 if index == 0 else 0.35,
                        "null_5th_percentile": 0.30,
                        "null_95th_percentile": 0.40,
                    },
                    "linear_trial_order_only": {
                        "balanced_accuracy": 0.40 if index == 1 else 0.35,
                        "null_5th_percentile": 0.30,
                        "null_95th_percentile": 0.40,
                    },
                    "sequence_order_and_previous_class": {
                        "balanced_accuracy": 0.30 if index == 2 else 0.35,
                        "null_5th_percentile": 0.30,
                        "null_95th_percentile": 0.40,
                    },
                },
            },
        }
    group_values = {
        "baseline_eeg_3class": 0.30,
        "linear_trial_order_only": 0.40,
        "sequence_order_and_previous_class": 0.30,
    }
    group_controls = {
        name: {
            "mean_balanced_accuracy": group_values[name],
            "group_null_5th_percentile": 0.30,
            "group_null_95th_percentile": 0.40,
        }
        for name in (
            "baseline_eeg_3class",
            "linear_trial_order_only",
            "sequence_order_and_previous_class",
        )
    }

    gate = evaluate_v2_sanity_gate(sessions, group_controls)

    assert gate["passed"] is True
    assert gate["group"]["checks"]["baseline_vs_stimulus"]["observed"] == pytest.approx(
        0.85
    )
    assert gate["group"]["checks"]["eligible_development_participants"]["observed"] == 3
    assert gate["sessions"][-1]["eligible_for_h1_h2"] is False
    assert gate["sessions"][-1]["failed_checks"] == ["baseline_vs_stimulus"]

    sessions["sub-03/ses-01"]["scores"]["baseline_vs_stimulus"][
        "balanced_accuracy"
    ] = 0.849
    failed_gate = evaluate_v2_sanity_gate(sessions, group_controls)
    assert failed_gate["passed"] is False
    assert "eligible_development_participants" in failed_gate["group"]["failed_checks"]


def test_time_resolved_analysis_helpers_use_aligned_synthetic_epochs() -> None:
    """Time-resolved response and classification helpers accept compact synthetic arrays."""
    rng = np.random.default_rng(42)
    times = np.arange(-0.5, 1.0 + 1e-9, 1.0 / 64.0)
    epochs = rng.normal(0.0, 1e-6, size=(30, 4, times.size))
    epochs[:, :, times >= 0.1] += 0.4e-6
    labels = np.tile(np.asarray(["flower", "guitar", "penguin"]), 10)

    response = _mean_response(epochs[:20], times, permutations=5)
    binary = time_resolved_binary_control(epochs[:20], times)
    category = time_resolved_category_curve(
        epochs,
        labels,
        times,
        model_name="shrinkage_lda",
        permutations=5,
    )
    cluster_base = np.asarray([0.3, 0.3, 0.34, 0.5, 0.6, 0.55, 0.34, 0.3])
    cluster_noise = np.asarray(
        [
            [-0.01, 0.0, -0.02, -0.01, 0.01, 0.0, -0.01, 0.0],
            [0.01, -0.01, 0.01, 0.0, -0.01, 0.01, 0.0, -0.01],
            [0.0, 0.01, -0.01, 0.01, 0.0, -0.01, 0.01, 0.0],
            [-0.01, -0.01, 0.0, -0.01, 0.01, 0.0, -0.01, 0.01],
        ]
    )
    cluster = _group_cluster_test(
        cluster_base + cluster_noise,
        np.arange(8, dtype=float) / 64.0,
    )

    assert response["trial_count"] == 20
    assert len(response["evoked_microvolts"]) == times.size
    assert binary["chance_level"] == 0.5
    assert len(binary["balanced_accuracy"]) == len(binary["window_starts_seconds"])
    assert category["fold_count"] >= 2
    assert len(category["balanced_accuracy"]) == len(category["window_starts_seconds"])
    assert len(category["permutation_null_scores"]) == 5
    assert cluster["participant_count"] == 4
    assert all(0.0 <= row["p_value"] <= 1.0 for row in cluster["clusters"])


def test_time_resolved_permutation_band_matches_foldwise_balanced_accuracy() -> None:
    """Vectorized test-label permutations preserve the fixed-fold balanced score."""
    labels = np.asarray(["a", "b", "c", "a", "b", "c"])
    predictions = np.asarray(["a", "b", "c", "c", "b", "a"])
    folds = [np.arange(labels.size)]
    scores = _permutation_band(
        labels,
        predictions,
        folds,
        seed=7,
        permutations=5,
    )
    rng = np.random.default_rng(7)
    expected = np.asarray(
        [
            np.mean(
                [
                    balanced_accuracy_score(
                        rng.permutation(labels[fold]),
                        predictions[fold],
                    )
                    for fold in folds
                ]
            )
            for _ in range(5)
        ]
    )

    assert scores.shape == (5,)
    assert np.allclose(scores, expected)
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_time_domain_analysis_stops_after_failed_v2_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed locked v2 gate blocks H1 even with the review acknowledgment."""
    repository = tmp_path / "repo"
    repository.mkdir()
    split_path = tmp_path / "participant_split.json"
    split_path.write_text(
        json.dumps(
            {
                "development": ["sub-03", "sub-010", "sub-015", "sub-018"],
                "confirmatory": ["sub-08"],
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )
    session_keys = (
        "sub-03/ses-03",
        "sub-010/ses-01",
        "sub-015/ses-01",
        "sub-015/ses-02",
        "sub-018/ses-01",
    )
    diagnostic_sessions = {
        key: {"participant": key.split("/", 1)[0], "session": key.split("/", 1)[1]}
        for key in session_keys
    }
    failed_gate = {
        "plan_tag": "analysis-plan-v2",
        "sessions": [
            {
                "participant": key.split("/", 1)[0],
                "session": key.split("/", 1)[1],
                "eligible_for_h1_h2": key == "sub-015/ses-01",
                "failed_checks": [] if key == "sub-015/ses-01" else ["check"],
            }
            for key in session_keys
        ],
        "group": {"passed": False, "failed_checks": ["baseline_category"]},
        "passed": False,
    }

    def allow_lock_check(_: Path) -> None:
        """Avoid requiring a temporary Git repository in this unit test."""

    def run_diagnostics(*args: object, **kwargs: object) -> dict[str, object]:
        """Return a deterministic failed-gate diagnostic without loading EEG."""
        return {
            "plan_tag": "analysis-plan-v2",
            "fixed_development_sessions": list(session_keys),
            "sessions": diagnostic_sessions,
            "v2_sanity_gate": failed_gate,
        }

    def unexpected_cache_load(*args: object) -> object:
        """Fail if a blocked H1 path attempts to prepare EEG caches."""
        pytest.fail("H1 cache preparation ran after the v2 gate failed")

    def unexpected_h1_search(*args: object, **kwargs: object) -> None:
        """Fail if the category search bypasses a failed v2 gate."""
        pytest.fail("H1 search ran after the v2 gate failed")

    monkeypatch.setattr(
        time_domain_analysis,
        "require_analysis_plan_lock",
        allow_lock_check,
    )
    monkeypatch.setattr(
        development_diagnostics,
        "run_development_diagnostics",
        run_diagnostics,
    )
    monkeypatch.setattr(
        time_domain_analysis,
        "_prepare_session",
        unexpected_cache_load,
    )
    monkeypatch.setattr(
        time_domain_analysis,
        "_evaluate_session",
        unexpected_h1_search,
    )

    report = time_domain_analysis.run_development_analysis(
        repository,
        participant_split_path=split_path,
        dataset_root=tmp_path / "dataset",
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )

    assert report["h1_search_run"] is False
    assert report["sanity_checks_reviewed_and_passed"] is False
    assert report["plan_tag"] == "analysis-plan-v2"
    assert report["v2_sanity_gate"]["passed"] is False
    assert report["confirmatory_data_accessed"] is False
    assert (tmp_path / "results" / "development_sanity_checks.json").is_file()
    assert not (tmp_path / "results" / "development_results.json").exists()
    with pytest.raises(RuntimeError, match="v2 development sanity gate failed"):
        time_domain_analysis.run_development_analysis(
            repository,
            participant_split_path=split_path,
            dataset_root=tmp_path / "dataset",
            cache_dir=tmp_path / "cache",
            results_dir=tmp_path / "results",
            sanity_checks_reviewed_and_passed=True,
        )
