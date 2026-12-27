"""Reproducible development-only diagnostics for the locked EEG preflight."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Sequence

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_1samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import _time_block_splits, balanced_training_indices
from .time_domain_analysis import (
    PERMUTATION_COUNT,
    TARGET_RATE,
    _baseline_vs_stimulus_check,
    _load_cache,
    _source_files,
)


DEVELOPMENT_SESSIONS = (
    ("sub-03", "ses-03"),
    ("sub-010", "ses-01"),
    ("sub-015", "ses-01"),
    ("sub-015", "ses-02"),
    ("sub-018", "ses-01"),
)
CLASS_NAMES = ("flower", "guitar", "penguin")
COMPLEXITY_NAMES = ("c", "m", "s")
ERP_CHANNELS = ("O1", "Oz", "O2", "POz", "PO3", "PO4", "Pz")
def _clean_event_name(value: object) -> str:
    """Remove LSL stream suffixes and numeric event prefixes from a BIDS label."""
    name = re.sub(r"###.*$", "", str(value)).strip()
    return re.sub(r"^[^,]*,\s*", "", name).strip()


def _parse_annotated_task(value: object) -> dict[str, str] | None:
    """Parse the task, modality, and category from one dataset event label."""
    name = _clean_event_name(value)
    task_match = re.match(r"^(Perception|Imagination)(.*)$", name, flags=re.IGNORECASE)
    class_match = re.search(
        r"(?:^|_)(flower|guitar|penguin)(?:_|$)", name, flags=re.IGNORECASE
    )
    if task_match is None or class_match is None:
        return None
    tail = task_match.group(2).lstrip("_").lower()
    if tail.startswith("image"):
        modality = "image"
    elif tail.startswith(("audio", "a_")) or tail == "a":
        modality = "audio"
    elif tail.startswith(("text", "t_")) or tail == "t":
        modality = "text"
    else:
        return None
    return {
        "task": task_match.group(1).lower(),
        "modality": modality,
        "label": class_match.group(1).lower(),
    }


def _inferred_task_duration(task: dict[str, str] | None) -> float | None:
    """Return paper-reported task duration, or None for non-task markers."""
    if task is None:
        return None
    if task["task"] == "imagination":
        return 4.0
    if task["modality"] in {"image", "t", "text"}:
        return 3.0
    if task["modality"] in {"a", "audio"}:
        return 2.0
    return None


def _read_event_table(event_path: Path) -> pd.DataFrame:
    """Read all session events in chronological order with inferred task metadata."""
    events = pd.read_csv(event_path, sep="\t")
    missing = {"onset", "duration", "trial_type"}.difference(events.columns)
    if missing:
        raise ValueError(
            f"{event_path} is missing columns: {', '.join(sorted(missing))}"
        )
    events = events.sort_values("onset", kind="stable").reset_index(drop=True)
    events["event_name"] = events["trial_type"].map(_clean_event_name)
    events["parsed_task"] = events["trial_type"].map(_parse_annotated_task)
    events["inferred_duration_seconds"] = events["parsed_task"].map(
        _inferred_task_duration
    )
    return events


def _runs(values: Sequence[str]) -> list[dict[str, object]]:
    """Compress an ordered label sequence into consecutive run lengths."""
    result: list[dict[str, object]] = []
    for value in values:
        if result and result[-1]["value"] == value:
            result[-1]["length"] = int(result[-1]["length"]) + 1
        else:
            result.append({"value": value, "length": 1})
    return result


def _chi_square_summary(table: pd.DataFrame) -> dict[str, object]:
    """Summarize a non-empty contingency table with Pearson's chi-square test."""
    statistic, p_value, degrees, _ = chi2_contingency(table.to_numpy(), correction=False)
    return {
        "table": table.to_dict(orient="index"),
        "chi_square": float(statistic),
        "degrees_of_freedom": int(degrees),
        "p_value": float(p_value),
    }


def _sequence_diagnostics(cache: object) -> dict[str, object]:
    """Describe class/complexity order and adjacent-trial dependence."""
    labels = np.asarray(cache.perception_labels, dtype=str)
    complexity = np.asarray(cache.perception_complexity, dtype=str)
    if labels.size != complexity.size or labels.size < 2:
        raise ValueError("Perception labels and complexity must align for sequence tests")
    class_transition = pd.crosstab(
        pd.Series(labels[:-1], name="previous_class"),
        pd.Series(labels[1:], name="current_class"),
    ).reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
    complexity_transition = pd.crosstab(
        pd.Series(complexity[:-1], name="previous_complexity"),
        pd.Series(labels[1:], name="current_class"),
    ).reindex(index=COMPLEXITY_NAMES, columns=CLASS_NAMES, fill_value=0)
    trial_sequence = [
        f"{label}-{level}" for label, level in zip(labels.tolist(), complexity.tolist())
    ]
    return {
        "trial_count": int(labels.size),
        "class_sequence": labels.tolist(),
        "complexity_sequence": complexity.tolist(),
        "class_complexity_sequence": trial_sequence,
        "class_run_lengths": _runs(labels.tolist()),
        "class_complexity_run_lengths": _runs(trial_sequence),
        "previous_class_to_current_class": _chi_square_summary(class_transition),
        "previous_complexity_to_current_class": _chi_square_summary(
            complexity_transition
        ),
        "class_counts": {
            label: int(np.count_nonzero(labels == label)) for label in CLASS_NAMES
        },
        "complexity_counts": {
            level: int(np.count_nonzero(complexity == level))
            for level in COMPLEXITY_NAMES
        },
    }


def _timeline_rows(events: pd.DataFrame, cache: object) -> list[dict[str, object]]:
    """Build one aligned all-modality predecessor timeline row per perception trial."""
    perceptual_rows: list[int] = []
    perceptual_descriptors: list[dict[str, str]] = []
    for index, descriptor in enumerate(events["parsed_task"].tolist()):
        if (
            descriptor is not None
            and descriptor["task"] == "perception"
            and descriptor["modality"] == "image"
        ):
            perceptual_rows.append(index)
            perceptual_descriptors.append(descriptor)
    if len(perceptual_rows) != len(cache.perception_onsets):
        raise ValueError(
            "BIDS pictorial perception count does not match the cached trial count"
        )
    aligned = events.iloc[perceptual_rows].reset_index(drop=True)
    if not np.allclose(
        aligned["onset"].to_numpy(dtype=float),
        cache.perception_onsets,
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError("BIDS pictorial perception onsets do not align with the cache")
    if [item["label"] for item in perceptual_descriptors] != list(cache.perception_labels):
        raise ValueError("BIDS pictorial perception classes do not align with the cache")

    rows: list[dict[str, object]] = []
    for trial_index, event_index in enumerate(perceptual_rows):
        current = events.iloc[event_index]
        previous = events.iloc[event_index - 1] if event_index else None
        immediate_descriptor = (
            previous["parsed_task"] if previous is not None else None
        )
        preceding_task_indices = [
            index
            for index in range(event_index)
            if pd.notna(events.iloc[index]["inferred_duration_seconds"])
        ]
        previous_task = (
            events.iloc[preceding_task_indices[-1]]
            if preceding_task_indices
            else None
        )
        immediate_duration = (
            float(previous["inferred_duration_seconds"])
            if previous is not None
            and pd.notna(previous["inferred_duration_seconds"])
            else None
        )
        immediate_task_end_gap = (
            float(current["onset"])
            - float(previous["onset"])
            - immediate_duration
            if previous is not None and immediate_duration is not None
            else None
        )
        immediate_event_duration = (
            immediate_duration
            if immediate_duration is not None
            else (
                float(previous["duration"]) if previous is not None else None
            )
        )
        immediate_event_end_gap = (
            float(current["onset"])
            - float(previous["onset"])
            - immediate_event_duration
            if previous is not None and immediate_event_duration is not None
            else None
        )
        descriptor = previous_task["parsed_task"] if previous_task is not None else None
        previous_task_onset = (
            float(previous_task["onset"]) if previous_task is not None else None
        )
        previous_duration = (
            float(previous_task["inferred_duration_seconds"])
            if previous_task is not None
            else None
        )
        latest_prior_task_end = (
            max(
                float(events.iloc[index]["onset"])
                + float(events.iloc[index]["inferred_duration_seconds"])
                for index in preceding_task_indices
            )
            if preceding_task_indices
            else None
        )
        previous_end_gap = (
            float(current["onset"]) - latest_prior_task_end
            if latest_prior_task_end is not None
            else None
        )
        modality = descriptor["modality"] if descriptor is not None else None
        overlap_seconds = (
            max(0.0, 0.5 - float(previous_end_gap))
            if previous_end_gap is not None
            else 0.0
        )
        context_rows: list[dict[str, object]] = []
        context_indices = [
            index
            for index in range(event_index)
            if float(current["onset"]) - float(events.iloc[index]["onset"]) <= 6.0
        ]
        for index in context_indices:
            context_event = events.iloc[index]
            context_descriptor = context_event["parsed_task"]
            context_duration = context_event["inferred_duration_seconds"]
            has_context_duration = pd.notna(context_duration)
            context_rows.append(
                {
                    "event": str(context_event["event_name"]),
                    "seconds_before_current_onset": float(
                        current["onset"] - context_event["onset"]
                    ),
                    "modality": (
                        context_descriptor["modality"]
                        if context_descriptor is not None
                        else None
                    ),
                    "class": (
                        context_descriptor["label"]
                        if context_descriptor is not None
                        else None
                    ),
                    "bids_duration_seconds": float(context_event["duration"]),
                    "inferred_task_duration_seconds": (
                        float(context_duration) if has_context_duration else None
                    ),
                    "task_end_gap_seconds": (
                        float(
                            current["onset"]
                            - context_event["onset"]
                            - context_duration
                        )
                        if has_context_duration
                        else None
                    ),
                }
            )
        row: dict[str, object] = {
            "participant": str(cache.participant),
            "session": str(cache.session),
            "perception_trial_index": trial_index,
            "perception_onset_seconds": float(current["onset"]),
            "perception_class": str(cache.perception_labels[trial_index]),
            "perception_complexity": str(cache.perception_complexity[trial_index]),
            "immediate_previous_event": (
                str(previous["event_name"]) if previous is not None else ""
            ),
            "immediate_previous_event_onset_seconds": (
                float(previous["onset"]) if previous is not None else None
            ),
            "immediate_previous_event_modality": (
                immediate_descriptor["modality"]
                if immediate_descriptor is not None
                else ""
            ),
            "immediate_previous_event_class": (
                immediate_descriptor["label"]
                if immediate_descriptor is not None
                else ""
            ),
            "preceding_annotated_events_within_6s": json.dumps(context_rows),
            "previous_task_event": (
                str(previous_task["event_name"]) if previous_task is not None else ""
            ),
            "previous_task_modality": modality or "",
            "previous_task_class": (
                descriptor["label"] if descriptor is not None else ""
            ),
            "previous_task_complexity": (
                str(
                    re.search(
                        r"_(?:c|m|s)$", str(previous_task["event_name"])
                    ).group(0)[1:]
                )
                if descriptor is not None
                and re.search(r"_(?:c|m|s)$", str(previous_task["event_name"]))
                else ""
            ),
            "previous_task_onset_seconds": previous_task_onset,
            "previous_event_bids_duration_seconds": (
                float(previous["duration"]) if previous is not None else None
            ),
            "previous_task_inferred_duration_seconds": previous_duration,
            "gap_from_previous_task_end_seconds": previous_end_gap,
            "immediate_previous_task_end_gap_seconds": immediate_task_end_gap,
            "immediate_previous_event_end_gap_seconds": immediate_event_end_gap,
            "previous_task_overlaps_baseline_seconds": overlap_seconds,
            "baseline_overlaps_previous_task": bool(overlap_seconds > 1e-9),
            "previous_event_is_explicit_rest_marker": bool(
                previous is not None
                and str(previous["event_name"]).lower() in {"start_baseline", "end_baseline"}
            ),
        }
        rows.append(row)
    return rows


def _sequence_features(
    events: pd.DataFrame,
    cache: object,
) -> dict[str, np.ndarray]:
    """Create label-free trial order and prior-label features aligned to perception."""
    timeline = _timeline_rows(events, cache)
    labels = np.asarray(cache.perception_labels, dtype=str)
    levels = np.asarray(cache.perception_complexity, dtype=str)
    previous_pictorial = np.concatenate((np.asarray(["START"]), labels[:-1]))
    previous_complexity = np.concatenate((np.asarray(["START"]), levels[:-1]))
    previous_annotated = np.asarray(
        [
            row["previous_task_class"] or "UNKNOWN"
            for row in timeline
        ],
        dtype=str,
    )
    return {
        "trial_order": np.linspace(0.0, 1.0, labels.size, dtype=float)[:, None],
        "previous_pictorial_class": _one_hot(previous_pictorial, (*CLASS_NAMES, "START")),
        "previous_pictorial_complexity": _one_hot(
            previous_complexity, (*COMPLEXITY_NAMES, "START")
        ),
        "previous_annotated_task_class": _one_hot(
            previous_annotated, (*CLASS_NAMES, "UNKNOWN")
        ),
    }


def _one_hot(values: np.ndarray, categories: Sequence[str]) -> np.ndarray:
    """Encode a fixed categorical feature set without looking at class labels."""
    lookup = {category: index for index, category in enumerate(categories)}
    unknown = sorted(set(values.tolist()).difference(lookup))
    if unknown:
        raise ValueError(f"Unexpected categorical feature values: {unknown}")
    encoded = np.zeros((values.size, len(categories)), dtype=float)
    encoded[np.arange(values.size), [lookup[value] for value in values.tolist()]] = 1.0
    return encoded


def _fold_diagnostics(
    labels: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray, int, int]],
) -> list[dict[str, object]]:
    """Record exact held-out block, class counts, and temporal-gap evaluation details."""
    return [
        {
            "fold": fold_index + 1,
            "test_original_trial_indices": test_indices.tolist(),
            "test_block_start_index": int(block_start),
            "test_block_end_index": int(block_end),
            "training_class_counts": {
                label: int(np.count_nonzero(labels[train_indices] == label))
                for label in CLASS_NAMES
            },
            "test_class_counts": {
                label: int(np.count_nonzero(labels[test_indices] == label))
                for label in CLASS_NAMES
            },
        }
        for fold_index, (train_indices, test_indices, block_start, block_end) in enumerate(
            splits
        )
    ]


def _permutation_summary(
    labels: np.ndarray,
    predictions: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[list[float], float]:
    """Shuffle test labels within each fixed block and summarize null balanced accuracy."""
    rng = np.random.default_rng(seed)
    null_scores: list[float] = []
    for _ in range(PERMUTATION_COUNT):
        fold_scores = [
            float(
                balanced_accuracy_score(
                    rng.permutation(labels[test_indices]), predicted
                )
            )
            for test_indices, predicted in predictions
        ]
        null_scores.append(float(np.mean(fold_scores)))
    return null_scores, float(np.mean(null_scores))


def _fit_fixed_features(
    features: np.ndarray,
    labels: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray, int, int]],
    seed: int,
    *,
    null_seed: int,
) -> dict[str, object]:
    """Evaluate a fixed logistic diagnostic on the locked temporal outer folds."""
    predictions: list[tuple[np.ndarray, np.ndarray]] = []
    fold_scores: list[float] = []
    for train_indices, test_indices, _, _ in splits:
        fit_indices = balanced_training_indices(labels, train_indices, seed=seed)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
        model.fit(features[fit_indices], labels[fit_indices])
        predicted = model.predict(features[test_indices])
        predictions.append((test_indices, predicted))
        fold_scores.append(
            float(balanced_accuracy_score(labels[test_indices], predicted))
        )
    null_scores, _ = _permutation_summary(labels, predictions, null_seed)
    observed = float(np.mean(fold_scores))
    evaluated_indices = np.sort(np.concatenate([item[0] for item in predictions]))
    predicted_all = np.concatenate([item[1] for item in predictions])
    truth_all = labels[evaluated_indices]
    return {
        "balanced_accuracy": observed,
        "accuracy": float(accuracy_score(truth_all, predicted_all)),
        "fold_balanced_accuracy": fold_scores,
        "tested_trial_count": int(evaluated_indices.size),
        "excluded_trial_count": int(labels.size - evaluated_indices.size),
        "permutation_count": PERMUTATION_COUNT,
        "null_mean": float(np.mean(null_scores)),
        "null_5th_percentile": float(np.percentile(null_scores, 5)),
        "null_95th_percentile": float(np.percentile(null_scores, 95)),
        "permutation_p_upper": float(
            (1 + np.count_nonzero(np.asarray(null_scores) >= observed))
            / (PERMUTATION_COUNT + 1)
        ),
        "null_scores": null_scores,
    }


def _fit_detrended_baseline(
    baseline_means: np.ndarray,
    labels: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray, int, int]],
    seed: int,
    *,
    null_seed: int,
) -> dict[str, object]:
    """Remove training-fitted linear trial trends from channel means before decoding."""
    predictions: list[tuple[np.ndarray, np.ndarray]] = []
    fold_scores: list[float] = []
    trial_order = np.linspace(0.0, 1.0, labels.size)
    for train_indices, test_indices, _, _ in splits:
        coefficients = np.polyfit(
            trial_order[train_indices],
            baseline_means[train_indices],
            deg=1,
        )
        train_trend = (
            trial_order[train_indices, None] * coefficients[0]
            + coefficients[1]
        )
        test_trend = (
            trial_order[test_indices, None] * coefficients[0]
            + coefficients[1]
        )
        train_features = baseline_means[train_indices] - train_trend
        test_features = baseline_means[test_indices] - test_trend
        fit_indices = balanced_training_indices(labels, train_indices, seed=seed)
        local_fit = np.searchsorted(train_indices, fit_indices)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
        model.fit(train_features[local_fit], labels[fit_indices])
        predicted = model.predict(test_features)
        predictions.append((test_indices, predicted))
        fold_scores.append(
            float(balanced_accuracy_score(labels[test_indices], predicted))
        )
    null_scores, _ = _permutation_summary(labels, predictions, null_seed)
    observed = float(np.mean(fold_scores))
    evaluated_indices = np.sort(np.concatenate([item[0] for item in predictions]))
    predicted_all = np.concatenate([item[1] for item in predictions])
    truth_all = labels[evaluated_indices]
    return {
        "balanced_accuracy": observed,
        "accuracy": float(accuracy_score(truth_all, predicted_all)),
        "fold_balanced_accuracy": fold_scores,
        "tested_trial_count": int(evaluated_indices.size),
        "excluded_trial_count": int(labels.size - evaluated_indices.size),
        "permutation_count": PERMUTATION_COUNT,
        "null_mean": float(np.mean(null_scores)),
        "null_5th_percentile": float(np.percentile(null_scores, 5)),
        "null_95th_percentile": float(np.percentile(null_scores, 95)),
        "permutation_p_upper": float(
            (1 + np.count_nonzero(np.asarray(null_scores) >= observed))
            / (PERMUTATION_COUNT + 1)
        ),
        "null_scores": null_scores,
    }


def _session_scores(cache: object, events: pd.DataFrame, seed: int) -> dict[str, object]:
    """Compute fixed-fold EEG and sequence controls without fitting H1 models."""
    labels = np.asarray(cache.perception_labels, dtype=str)
    splits = _time_block_splits(
        labels,
        n_splits=5,
        min_test_per_class=5,
        gap_trials=5,
        seed=seed,
    )
    baseline_time_mask = (
        (cache.perception_times >= -0.5 - 1e-9)
        & (cache.perception_times < 0.0 - 1e-9)
    )
    baseline = cache.perception_epochs[:, :, baseline_time_mask]
    sequence_features = _sequence_features(events, cache)
    baseline_features = baseline.reshape(labels.size, -1)
    per_channel_baseline_means = baseline.mean(axis=2)
    controls: dict[str, dict[str, object]] = {
        "baseline_eeg_3class": _fit_fixed_features(
            baseline_features,
            labels,
            splits,
            seed,
            null_seed=seed + 3000,
        ),
        "linear_trial_order_only": _fit_fixed_features(
            sequence_features["trial_order"],
            labels,
            splits,
            seed,
            null_seed=seed + 3001,
        ),
        "previous_pictorial_class_only": _fit_fixed_features(
            sequence_features["previous_pictorial_class"],
            labels,
            splits,
            seed,
            null_seed=seed + 3002,
        ),
        "previous_pictorial_complexity_only": _fit_fixed_features(
            sequence_features["previous_pictorial_complexity"],
            labels,
            splits,
            seed,
            null_seed=seed + 3003,
        ),
        "previous_annotated_task_class_only": _fit_fixed_features(
            sequence_features["previous_annotated_task_class"],
            labels,
            splits,
            seed,
            null_seed=seed + 3004,
        ),
        "sequence_order_and_previous_class": _fit_fixed_features(
            np.column_stack(
                (
                    sequence_features["trial_order"],
                    sequence_features["previous_annotated_task_class"],
                )
            ),
            labels,
            splits,
            seed,
            null_seed=seed + 3006,
        ),
        "baseline_channel_means_linear_detrended": _fit_detrended_baseline(
            per_channel_baseline_means,
            labels,
            splits,
            seed,
            null_seed=seed + 3005,
        ),
    }
    controls["baseline_eeg_3class"].update(
        {
            "chance_level": 1.0 / 3.0,
            "class_counts": {
                label: int(np.count_nonzero(labels == label)) for label in CLASS_NAMES
            },
            "fold_count": len(splits),
            "gap_trials": 5,
            "fold_details": _fold_diagnostics(labels, splits),
        }
    )
    return {
        "trial_count": int(labels.size),
        "class_counts": {
            label: int(np.count_nonzero(labels == label)) for label in CLASS_NAMES
        },
        "fold_count": len(splits),
        "gap_trials": 5,
        "fold_details": _fold_diagnostics(labels, splits),
        "baseline_vs_stimulus": _baseline_vs_stimulus_check(cache, seed),
        "controls": controls,
    }


def _erp_figure(cache: object, output_path: Path) -> dict[str, object]:
    """Save uncorrected and baseline-corrected pooled posterior-channel ERPs."""
    available = [name for name in ERP_CHANNELS if name in cache.channel_names]
    if not available:
        raise ValueError(f"No requested ERP channels are present for {cache.participant}")
    channel_indices = [cache.channel_names.index(name) for name in available]
    time_mask = (cache.perception_times >= -0.5 - 1e-9) & (
        cache.perception_times <= 0.8 + 1e-9
    )
    times = cache.perception_times[time_mask]
    epochs = cache.perception_epochs[:, channel_indices, :][:, :, time_mask]
    correction_mask = (times >= -0.2 - 1e-9) & (times < 0.0 - 1e-9)
    if not np.any(correction_mask):
        raise ValueError("The requested -0.2 to 0 second ERP baseline is empty")
    corrected = epochs - epochs[:, :, correction_mask].mean(axis=2, keepdims=True)
    uncorrected_average = epochs.mean(axis=0) * 1e6
    corrected_average = corrected.mean(axis=0) * 1e6

    figure, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for axis, average, title in (
        (axes[0], uncorrected_average, "Uncorrected trial average"),
        (axes[1], corrected_average, "Baseline-corrected (-0.2 to 0 s)"),
    ):
        for channel_index, channel_name in enumerate(available):
            axis.plot(times, average[channel_index], label=channel_name, linewidth=1.1)
        axis.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
        axis.axvspan(0.08, 0.25, color="gold", alpha=0.14, label="80-250 ms")
        axis.set_ylabel("Voltage (µV)")
        axis.set_title(title)
        axis.grid(alpha=0.2)
    axes[1].set_xlabel("Time from BIDS event onset (s)")
    axes[0].legend(ncol=4, fontsize=8, loc="best")
    figure.suptitle(
        f"{cache.participant}/{cache.session} perception ERP; "
        f"all {len(cache.perception_labels)} pictorial trials pooled"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

    response_mask = (times >= 0.08 - 1e-9) & (times <= 0.25 + 1e-9)
    peak_results: dict[str, object] = {}
    for label, average in (
        ("uncorrected", uncorrected_average),
        ("baseline_corrected", corrected_average),
    ):
        response = average[:, response_mask]
        local_time = times[response_mask]
        peak_flat = int(np.argmax(np.abs(response)))
        channel_index, time_index = np.unravel_index(peak_flat, response.shape)
        positive_flat = int(np.argmax(response))
        positive_channel, positive_time = np.unravel_index(positive_flat, response.shape)
        negative_flat = int(np.argmin(response))
        negative_channel, negative_time = np.unravel_index(negative_flat, response.shape)
        peak_results[label] = {
            "largest_absolute_peak": {
                "channel": available[channel_index],
                "latency_seconds": float(local_time[time_index]),
                "amplitude_microvolts": float(response[channel_index, time_index]),
            },
            "largest_positive_peak": {
                "channel": available[positive_channel],
                "latency_seconds": float(local_time[positive_time]),
                "amplitude_microvolts": float(response[positive_channel, positive_time]),
            },
            "largest_negative_peak": {
                "channel": available[negative_channel],
                "latency_seconds": float(local_time[negative_time]),
                "amplitude_microvolts": float(response[negative_channel, negative_time]),
            },
        }
    return {
        "figure": str(output_path),
        "channels_plotted": available,
        "channels_requested_but_missing": [
            name for name in ERP_CHANNELS if name not in available
        ],
        "response_peaks_80_250ms": peak_results,
    }


def _sub018_channel_quality(
    cache: object,
    event_path: Path,
    fif_files: Sequence[Path],
) -> dict[str, object]:
    """Screen sub-018 cached signal scale and inspect recorded channel metadata."""
    baseline_mask = (cache.perception_times >= -0.5 - 1e-9) & (
        cache.perception_times < 0.0 - 1e-9
    )
    early_stimulus_mask = (cache.perception_times >= 0.0) & (
        cache.perception_times < 0.5
    )
    baseline = cache.perception_epochs[:, :, baseline_mask]
    early_stimulus = cache.perception_epochs[:, :, early_stimulus_mask]
    channel_sd = np.std(baseline, axis=(0, 2))
    median_sd = float(np.median(channel_sd))
    channel_screen = {
        name: {
            "baseline_standard_deviation_microvolts": float(channel_sd[index] * 1e6),
            "relative_to_median": float(channel_sd[index] / median_sd),
        }
        for index, name in enumerate(cache.channel_names)
    }
    channels_path = event_path.with_name(
        event_path.name.replace("_events.tsv", "_channels.tsv")
    )
    channel_metadata: dict[str, object] = {
        "path": str(channels_path),
        "present": channels_path.is_file(),
    }
    if channels_path.is_file():
        metadata = pd.read_csv(channels_path, sep="\t")
        status_counts = (
            metadata["status"].fillna("unspecified").value_counts().to_dict()
            if "status" in metadata.columns
            else {}
        )
        channel_metadata.update(
            {
                "row_count": int(len(metadata)),
                "columns": metadata.columns.tolist(),
                "status_counts": {str(key): int(value) for key, value in status_counts.items()},
                "has_interpolation_provenance": any(
                    "interpol" in str(column).lower()
                    for column in metadata.columns
                ),
            }
        )
    raw = mne.io.read_raw_fif(fif_files[0], preload=False, verbose="ERROR")
    bad_channels = list(raw.info["bads"])
    annotation_descriptions = list(raw.annotations.description)
    raw.close()
    return {
        "baseline_rms_microvolts": float(np.sqrt(np.mean(baseline**2)) * 1e6),
        "early_stimulus_rms_microvolts": float(
            np.sqrt(np.mean(early_stimulus**2)) * 1e6
        ),
        "early_stimulus_to_baseline_rms_ratio": float(
            np.sqrt(np.mean(early_stimulus**2)) / np.sqrt(np.mean(baseline**2))
        ),
        "median_channel_baseline_sd_microvolts": median_sd * 1e6,
        "flat_channels_below_0.1x_median_sd": [
            name
            for name, values in channel_screen.items()
            if values["relative_to_median"] < 0.1
        ],
        "noisy_channels_above_5x_median_sd": [
            name
            for name, values in channel_screen.items()
            if values["relative_to_median"] > 5.0
        ],
        "channel_baseline_screen": channel_screen,
        "bids_channel_metadata": channel_metadata,
        "fif_bad_channels": bad_channels,
        "fif_annotation_count": int(len(annotation_descriptions)),
        "fif_bad_edge_annotations": sorted(
            {
                description
                for description in annotation_descriptions
                if description.upper().startswith(("BAD", "EDGE"))
            }
        ),
        "interpolation_provenance_available": bool(
            channel_metadata.get("has_interpolation_provenance", False)
        ),
    }


def _group_summaries(sessions: dict[str, dict[str, object]]) -> dict[str, object]:
    """Aggregate session controls at the participant unit with bootstrap and null checks."""
    participant_values: dict[str, dict[str, list[float]]] = {}
    participant_nulls: dict[str, dict[str, list[np.ndarray]]] = {}
    for key, report in sessions.items():
        participant = str(report["participant"])
        participant_values.setdefault(participant, {})
        participant_nulls.setdefault(participant, {})
        for control_name, result in report["scores"]["controls"].items():
            participant_values[participant].setdefault(control_name, []).append(
                float(result["balanced_accuracy"])
            )
            participant_nulls[participant].setdefault(control_name, []).append(
                np.asarray(result["null_scores"], dtype=float)
            )

    controls: dict[str, object] = {}
    for control_name in next(iter(participant_values.values())):
        participant_names = sorted(participant_values)
        observed = np.asarray(
            [
                np.mean(participant_values[name][control_name])
                for name in participant_names
            ],
            dtype=float,
        )
        observed_mean = float(observed.mean())
        bootstrap_rng = np.random.default_rng(42)
        bootstrap_indices = bootstrap_rng.integers(
            0, observed.size, size=(10_000, observed.size)
        )
        bootstrap_means = observed[bootstrap_indices].mean(axis=1)
        group_null_rng = np.random.default_rng(7401)
        group_null_values = []
        for _ in range(PERMUTATION_COUNT):
            null_participant_values = []
            for participant in participant_names:
                session_nulls = participant_nulls[participant][control_name]
                participant_session_nulls = [
                    values[group_null_rng.integers(0, values.size)]
                    for values in session_nulls
                ]
                null_participant_values.append(float(np.mean(participant_session_nulls)))
            group_null_values.append(float(np.mean(null_participant_values)))
        controls[control_name] = {
            "participant_names": participant_names,
            "participant_scores": observed.tolist(),
            "participant_count": int(observed.size),
            "mean_balanced_accuracy": observed_mean,
            "chance_level": 1.0 / 3.0,
            "bootstrap_95_percentile_ci": [
                float(value)
                for value in np.percentile(bootstrap_means, [2.5, 97.5])
            ],
            "group_null_mean": float(np.mean(group_null_values)),
            "group_null_5th_percentile": float(np.percentile(group_null_values, 5)),
            "group_null_95th_percentile": float(np.percentile(group_null_values, 95)),
            "group_null_upper_p": float(
                (1 + np.count_nonzero(np.asarray(group_null_values) >= observed_mean))
                / (PERMUTATION_COUNT + 1)
            ),
            "one_sided_t_test_vs_chance_p": float(
                ttest_1samp(observed, popmean=1.0 / 3.0, alternative="greater").pvalue
            ),
            "group_null_replicates": group_null_values,
        }
    return controls


def _null_interval_check(
    observed: float,
    lower: float,
    upper: float,
) -> dict[str, object]:
    """Report whether an observed score falls inside an inclusive null interval."""
    return {
        "observed": observed,
        "null_interval": [lower, upper],
        "passed": lower <= observed <= upper,
    }


def evaluate_v2_sanity_gate(
    sessions: dict[str, dict[str, object]],
    group_controls: dict[str, object],
) -> dict[str, object]:
    """Evaluate the locked v2 session and participant-equal group sanity gates."""
    if not sessions:
        raise ValueError("At least one development session is required for the v2 gate")

    session_results: list[dict[str, object]] = []
    participant_binary_scores: dict[str, list[float]] = {}
    eligible_participants: set[str] = set()
    for report in sessions.values():
        participant = str(report["participant"])
        session = str(report["session"])
        scores = report["scores"]
        controls = scores["controls"]
        binary_score = float(scores["baseline_vs_stimulus"]["balanced_accuracy"])
        baseline = controls["baseline_eeg_3class"]
        order = controls["linear_trial_order_only"]
        combined = controls["sequence_order_and_previous_class"]
        checks = {
            "baseline_vs_stimulus": {
                "observed": binary_score,
                "minimum": 0.85,
                "passed": binary_score >= 0.85,
            },
            "baseline_category": _null_interval_check(
                float(baseline["balanced_accuracy"]),
                float(baseline["null_5th_percentile"]),
                float(baseline["null_95th_percentile"]),
            ),
            "linear_trial_order_only": _null_interval_check(
                float(order["balanced_accuracy"]),
                float(order["null_5th_percentile"]),
                float(order["null_95th_percentile"]),
            ),
            "sequence_order_and_previous_class": _null_interval_check(
                float(combined["balanced_accuracy"]),
                float(combined["null_5th_percentile"]),
                float(combined["null_95th_percentile"]),
            ),
        }
        passed = all(bool(check["passed"]) for check in checks.values())
        if passed:
            eligible_participants.add(participant)
        session_results.append(
            {
                "participant": participant,
                "session": session,
                "checks": checks,
                "eligible_for_h1_h2": passed,
                "failed_checks": [
                    name for name, check in checks.items() if not check["passed"]
                ],
            }
        )
        participant_binary_scores.setdefault(participant, []).append(binary_score)

    participant_names = sorted(participant_binary_scores)
    participant_means = [
        float(np.mean(participant_binary_scores[name])) for name in participant_names
    ]
    group_binary_mean = float(np.mean(participant_means))
    baseline_group = group_controls["baseline_eeg_3class"]
    order_group = group_controls["linear_trial_order_only"]
    combined_group = group_controls["sequence_order_and_previous_class"]
    group_checks = {
        "baseline_vs_stimulus": {
            "observed": group_binary_mean,
            "minimum": 0.85,
            "participant_means": dict(zip(participant_names, participant_means)),
            "passed": group_binary_mean >= 0.85,
        },
        "baseline_category": _null_interval_check(
            float(baseline_group["mean_balanced_accuracy"]),
            float(baseline_group["group_null_5th_percentile"]),
            float(baseline_group["group_null_95th_percentile"]),
        ),
        "linear_trial_order_only": _null_interval_check(
            float(order_group["mean_balanced_accuracy"]),
            float(order_group["group_null_5th_percentile"]),
            float(order_group["group_null_95th_percentile"]),
        ),
        "sequence_order_and_previous_class": _null_interval_check(
            float(combined_group["mean_balanced_accuracy"]),
            float(combined_group["group_null_5th_percentile"]),
            float(combined_group["group_null_95th_percentile"]),
        ),
        "eligible_development_participants": {
            "observed": len(eligible_participants),
            "minimum": 3,
            "cohort_size": 4,
            "eligible_participants": sorted(eligible_participants),
            "passed": (
                len(participant_names) == 4 and len(eligible_participants) >= 3
            ),
        },
    }
    failed_checks = [
        name for name, check in group_checks.items() if not check["passed"]
    ]
    return {
        "plan_tag": "analysis-plan-v2",
        "sessions": session_results,
        "group": {
            "checks": group_checks,
            "passed": not failed_checks,
            "failed_checks": failed_checks,
        },
        "passed": not failed_checks,
    }


def run_development_diagnostics(
    repository_root: Path,
    *,
    dataset_root: Path | None = None,
    cache_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Generate timeline, sequence, ERP, and sanity-control evidence for development data."""
    repository_root = Path(repository_root).resolve()
    dataset_root = Path(dataset_root or repository_root / "data" / "ds004306")
    cache_dir = Path(
        cache_dir
        or repository_root / "data" / "cache" / "ds004306" / "time_domain_v1"
    )
    output_dir = Path(
        output_dir or repository_root / "docs" / "development_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    session_results: dict[str, dict[str, object]] = {}
    timeline_records: list[dict[str, object]] = []
    for participant, session in DEVELOPMENT_SESSIONS:
        key = f"{participant}/{session}"
        event_path, _, fif_files = _source_files(dataset_root, participant, session)
        cache_path = cache_dir / f"{participant}_{session}.npz"
        cache = _load_cache(cache_path)
        if (cache.participant, cache.session) != (participant, session):
            raise ValueError(f"Cache identity mismatch for {key}")
        events = _read_event_table(event_path)
        timeline_records.extend(_timeline_rows(events, cache))
        erp = _erp_figure(cache, output_dir / f"erp_{participant}_{session}.png")
        result: dict[str, object] = {
            "participant": participant,
            "session": session,
            "event_count": int(len(events)),
            "bids_duration_values": sorted(
                float(value) for value in events["duration"].dropna().unique()
            ),
            "sequence": _sequence_diagnostics(cache),
            "timeline_summary": {
                "perception_trials": int(len(cache.perception_labels)),
                "trials_with_inferred_previous_task": int(
                    sum(
                        row["previous_task_inferred_duration_seconds"] is not None
                        and pd.notna(row["previous_task_inferred_duration_seconds"])
                        for row in timeline_records
                        if row["participant"] == participant
                        and row["session"] == session
                    )
                ),
                "immediate_previous_event_modality_counts": {
                    str(modality or "rest_or_other"): int(count)
                    for modality, count in (
                        pd.Series(
                            [
                                row["immediate_previous_event_modality"]
                                for row in timeline_records
                                if row["participant"] == participant
                                and row["session"] == session
                            ]
                        )
                        .replace("", "rest_or_other")
                        .value_counts()
                        .items()
                    )
                },
                "explicit_rest_marker_predecessors": int(
                    sum(
                        row["previous_event_is_explicit_rest_marker"]
                        for row in timeline_records
                        if row["participant"] == participant
                        and row["session"] == session
                    )
                ),
            },
            "scores": _session_scores(cache, events, seed),
            "erp": erp,
            "source_event_path": str(event_path),
        }
        if participant == "sub-018":
            result["sub018_channel_quality"] = _sub018_channel_quality(
                cache, event_path, fif_files
            )
        session_results[key] = result

    timeline_path = output_dir / "perception_trial_timeline.csv"
    timeline_frame = pd.DataFrame(timeline_records)
    timeline_frame.to_csv(timeline_path, index=False)
    overlap_summary = {}
    for participant, session in DEVELOPMENT_SESSIONS:
        subset = timeline_frame.loc[
            (timeline_frame["participant"] == participant)
            & (timeline_frame["session"] == session)
        ]
        gaps = subset["immediate_previous_event_end_gap_seconds"].dropna().astype(float)
        overlap_summary[f"{participant}/{session}"] = {
            "perception_trials": int(len(subset)),
            "previous_task_end_gap_min_seconds": (
                float(gaps.min()) if not gaps.empty else None
            ),
            "previous_task_end_gap_median_seconds": (
                float(gaps.median()) if not gaps.empty else None
            ),
            "previous_task_end_gap_max_seconds": (
                float(gaps.max()) if not gaps.empty else None
            ),
            "previous_events_ending_under_0.5_seconds_before_onset": int(
                np.count_nonzero(gaps < 0.5)
            ),
            "baseline_overlap_trial_count": int(
                subset["baseline_overlaps_previous_task"].sum()
            ),
            "preceding_explicit_rest_marker_count": int(
                subset["previous_event_is_explicit_rest_marker"].sum()
            ),
        }
    group_controls = _group_summaries(session_results)
    report: dict[str, object] = {
        "analysis": "development-only diagnostic controls; no H1/H2",
        "dataset": "OpenNeuro ds004306 v1.0.1",
        "plan_tag": "analysis-plan-v2",
        "seed": seed,
        "chance_level": 1.0 / 3.0,
        "folds": "up to five class-balanced contiguous time blocks",
        "gap_trials": 5,
        "permutation_count": PERMUTATION_COUNT,
        "fixed_development_sessions": [f"{p}/{s}" for p, s in DEVELOPMENT_SESSIONS],
        "confirmatory_data_accessed": False,
        "synthetic_data_used": False,
        "h1_or_h2_run": False,
        "task_duration_source": (
            "Wilson et al. (2023) methods/Table 2; durations are inferred because "
            "BIDS duration fields are zero."
        ),
        "timeline": overlap_summary,
        "sessions": session_results,
        "group_controls": group_controls,
        "v2_sanity_gate": evaluate_v2_sanity_gate(session_results, group_controls),
        "timeline_csv": str(timeline_path),
        "source_references": [
            "https://doi.org/10.1038/s41597-023-02287-9",
            "https://github.com/hWils/Semantics-EEG-Perception-and-Imagination",
        ],
    }
    (output_dir / "development_diagnostics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run development-only diagnostics and print their saved JSON summary."""
    parser = argparse.ArgumentParser(
        description="Generate EEG timing, sequence, ERP, and sanity diagnostics."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    report = run_development_diagnostics(
        args.repository_root,
        dataset_root=args.dataset_root,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
