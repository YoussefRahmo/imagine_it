"""Development-only time-resolved response and perception decoding analyses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.stats import t, ttest_1samp
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import _time_block_splits, balanced_training_indices
from .task_control import contiguous_pair_splits
from .time_domain_analysis import SessionCache, _load_cache, _source_files
from .development_diagnostics import DEVELOPMENT_SESSIONS


CHANCE_LEVEL = 1.0 / 3.0
PERMUTATION_COUNT = 199
BOOTSTRAP_COUNT = 10_000
WINDOW_SAMPLES = 5
WINDOW_SECONDS = WINDOW_SAMPLES / 64.0
GAP_TRIALS = 5
DEVELOPMENT_PARTICIPANTS = ("sub-03", "sub-010", "sub-015", "sub-018")
CHANNEL_SETS = ("posterior", "all")
MODELS = ("shrinkage_lda", "logistic_regression")


def _channel_indices(cache: SessionCache, channel_set: str) -> tuple[int, ...]:
    """Return channel indices for the fixed primary posterior or secondary all set."""
    if channel_set == "posterior":
        names = cache.posterior_channels
    elif channel_set == "all":
        names = cache.channel_names
    else:
        raise ValueError(f"Unknown channel set: {channel_set}")
    indices = tuple(cache.channel_names.index(name) for name in names)
    if not indices:
        raise ValueError(f"No channels selected for {channel_set}")
    return indices


def _window_starts(
    times: np.ndarray,
    start: float,
    stop: float,
    *,
    window_samples: int,
) -> np.ndarray:
    """Return consecutive sample starts whose complete window lies in the range."""
    time_values = np.asarray(times, dtype=float)
    if time_values.ndim != 1 or time_values.size < WINDOW_SAMPLES:
        raise ValueError("Time axis must contain at least one complete analysis window")
    if not np.all(np.diff(time_values) > 0):
        raise ValueError("Time axis must increase strictly")
    candidates = np.flatnonzero(
        (time_values >= start - 1e-9)
        & (
            time_values + (window_samples - 1) / 64.0
            <= stop + 1e-9
        )
    )
    if candidates.size == 0:
        raise ValueError(f"No {WINDOW_SECONDS:.3f}-second windows in [{start}, {stop}]")
    return candidates


def _classifier(model_name: str, seed: int):
    """Create one prespecified fold-local standardized classifier."""
    if model_name == "shrinkage_lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown classifier: {model_name}")
    return make_pipeline(StandardScaler(), estimator)


def _fold_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    test_indices: Sequence[np.ndarray],
) -> list[float]:
    """Compute one balanced-accuracy score per fixed held-out block."""
    return [
        float(balanced_accuracy_score(labels[indices], predictions[indices]))
        for indices in test_indices
    ]


def _permutation_band(
    labels: np.ndarray,
    predictions: np.ndarray,
    test_indices: Sequence[np.ndarray],
    *,
    seed: int,
    permutations: int = PERMUTATION_COUNT,
) -> np.ndarray:
    """Shuffle held-out labels within each fixed fold against fixed predictions."""
    if permutations < 1:
        raise ValueError("At least one permutation is required")
    rng = np.random.default_rng(seed)
    null_scores = np.zeros(permutations, dtype=float)
    for indices in test_indices:
        shuffled_labels = np.stack(
            [rng.permutation(labels[indices]) for _ in range(permutations)]
        )
        fold_scores = np.zeros(permutations, dtype=float)
        classes = np.unique(labels[indices])
        predicted = predictions[indices]
        for class_name in classes:
            class_rows = shuffled_labels == class_name
            class_counts = class_rows.sum(axis=1)
            correct = class_rows & (predicted[None, :] == class_name)
            fold_scores += correct.sum(axis=1) / class_counts / classes.size
        null_scores += fold_scores / len(test_indices)
    return null_scores


def time_resolved_binary_control(
    epochs: np.ndarray,
    times: np.ndarray,
    *,
    seed: int = 42,
    window_samples: int = WINDOW_SAMPLES,
) -> dict[str, object]:
    """Score paired baseline-versus-stimulus shrinkage-LDA at each post-onset window."""
    data = np.asarray(epochs, dtype=float)
    time_values = np.asarray(times, dtype=float)
    if data.ndim != 3 or data.shape[2] != time_values.size:
        raise ValueError("Epochs must be trials x channels x aligned time samples")
    if window_samples < 3 or window_samples > 5:
        raise ValueError("The response control window must contain 3 to 5 samples")
    start_indices = _window_starts(
        time_values,
        0.0,
        1.0,
        window_samples=window_samples,
    )
    baseline_indices = np.flatnonzero(
        (time_values >= -0.2 - 1e-9) & (time_values < -1e-9)
    )
    if baseline_indices.size < window_samples:
        raise ValueError("Pre-stimulus baseline is too short for the paired control")
    baseline_start = int(baseline_indices.size - window_samples)
    labels = np.tile(np.asarray(["baseline", "stimulus"]), data.shape[0])
    splits = contiguous_pair_splits(
        data.shape[0],
        n_splits=5,
        gap_pairs=GAP_TRIALS,
    )
    trial_folds = [
        (train_indices[::2] // 2, test_indices[::2] // 2)
        for train_indices, test_indices in splits
    ]
    scores: list[float] = []
    fold_scores: list[list[float]] = []
    starts_seconds: list[float] = []
    tested_counts: list[int] = []
    for start_index in start_indices:
        baseline = data[:, :, baseline_indices[baseline_start : baseline_start + window_samples]]
        stimulus = data[:, :, start_index : start_index + window_samples]
        features = np.empty((2 * data.shape[0], data.shape[1]))
        features[0::2] = baseline.mean(axis=2)
        features[1::2] = stimulus.mean(axis=2)
        predictions = np.empty(labels.shape, dtype=labels.dtype)
        all_fold_scores = []
        tested = []
        for fold_index, (train_trials, test_trials) in enumerate(trial_folds):
            train_indices = np.sort(
                np.concatenate((2 * train_trials, 2 * train_trials + 1))
            )
            test_indices = np.sort(
                np.concatenate((2 * test_trials, 2 * test_trials + 1))
            )
            model = _classifier("shrinkage_lda", seed + fold_index)
            model.fit(features[train_indices], labels[train_indices])
            predictions[test_indices] = model.predict(features[test_indices])
            all_fold_scores.append(
                float(
                    balanced_accuracy_score(
                        labels[test_indices], predictions[test_indices]
                    )
                )
            )
            tested.extend(test_indices.tolist())
        scores.append(float(np.mean(all_fold_scores)))
        fold_scores.append(all_fold_scores)
        starts_seconds.append(float(time_values[start_index]))
        tested_counts.append(len(tested) // 2)
    best_index = int(np.argmax(scores))
    return {
        "window_starts_seconds": starts_seconds,
        "window_ends_seconds": [
            float(value + window_samples / 64.0) for value in starts_seconds
        ],
        "balanced_accuracy": scores,
        "fold_balanced_accuracy": fold_scores,
        "window_samples": window_samples,
        "window_seconds": window_samples / 64.0,
        "fold_count": len(splits),
        "gap_pairs": GAP_TRIALS,
        "tested_pairs_per_fold": [
            int(len(test_indices) // 2) for _, test_indices in splits
        ],
        "best_window": {
            "start_seconds": starts_seconds[best_index],
            "end_seconds": starts_seconds[best_index] + window_samples / 64.0,
            "balanced_accuracy": scores[best_index],
        },
        "interpretation_note": (
            "Best of the prespecified sliding diagnostic windows; descriptive "
            "and not an independently validated estimate."
        ),
        "chance_level": 0.5,
    }


def time_resolved_category_curve(
    epochs: np.ndarray,
    labels: Sequence[str],
    times: np.ndarray,
    *,
    model_name: str = "shrinkage_lda",
    seed: int = 42,
    permutations: int = PERMUTATION_COUNT,
    window_samples: int = WINDOW_SAMPLES,
) -> dict[str, object]:
    """Evaluate fold-local 3-class decoding and fixed-fold label-null bands over time."""
    data = np.asarray(epochs, dtype=float)
    label_values = np.asarray(labels, dtype=str)
    time_values = np.asarray(times, dtype=float)
    if data.ndim != 3 or data.shape[0] != label_values.size:
        raise ValueError("Epoch trial count must match the one-dimensional label array")
    if data.shape[2] != time_values.size:
        raise ValueError("Epoch time dimension must align with the time axis")
    if window_samples < 3 or window_samples > 8:
        raise ValueError("Category window must contain 3 to 8 samples")
    starts = _window_starts(
        time_values,
        -0.5,
        1.0,
        window_samples=window_samples,
    )
    splits = _time_block_splits(
        label_values,
        n_splits=5,
        min_test_per_class=5,
        gap_trials=GAP_TRIALS,
        seed=seed,
    )
    results: list[float] = []
    fold_results: list[list[float]] = []
    null_rows: list[np.ndarray] = []
    fold_test_indices = [test_indices for _, test_indices, _, _ in splits]
    split_details = [
        {
            "test_indices": test_indices.tolist(),
            "train_indices": train_indices.tolist(),
            "test_class_counts": {
                name: int(np.count_nonzero(label_values[test_indices] == name))
                for name in np.unique(label_values)
            },
        }
        for train_indices, test_indices, _, _ in splits
    ]
    for time_index, start_index in enumerate(starts):
        features = data[:, :, start_index : start_index + window_samples].mean(axis=2)
        predictions = np.empty(label_values.shape, dtype=label_values.dtype)
        scores = []
        tested = []
        for fold_index, (train_indices, test_indices, _, _) in enumerate(splits):
            balanced_train = balanced_training_indices(
                label_values,
                train_indices,
                seed=seed + fold_index,
            )
            model = _classifier(model_name, seed + fold_index)
            model.fit(features[balanced_train], label_values[balanced_train])
            predictions[test_indices] = model.predict(features[test_indices])
            scores.append(
                float(
                    balanced_accuracy_score(
                        label_values[test_indices], predictions[test_indices]
                    )
                )
            )
            tested.extend(test_indices.tolist())
        results.append(float(np.mean(scores)))
        fold_results.append(scores)
        null_rows.append(
            _permutation_band(
                label_values,
                predictions,
                fold_test_indices,
                seed=seed + 10_000 + time_index,
                permutations=permutations,
            )
        )
    null_matrix = np.stack(null_rows, axis=1)
    return {
        "model": model_name,
        "window_samples": window_samples,
        "window_seconds": window_samples / 64.0,
        "window_starts_seconds": time_values[starts].astype(float).tolist(),
        "window_ends_seconds": (
            time_values[starts] + window_samples / 64.0
        ).astype(float).tolist(),
        "balanced_accuracy": results,
        "fold_balanced_accuracy": fold_results,
        "permutation_count": permutations,
        "permutation_method": (
            "Within each fixed held-out block, shuffle the observed test labels "
            "against fixed out-of-fold predictions; this is a conditional "
            "label-null band and does not refit a classifier per permutation."
        ),
        "permutation_null_mean": null_matrix.mean(axis=0).astype(float).tolist(),
        "permutation_5th_percentile": np.percentile(
            null_matrix, 5, axis=0
        ).astype(float).tolist(),
        "permutation_95th_percentile": np.percentile(
            null_matrix, 95, axis=0
        ).astype(float).tolist(),
        "permutation_null_scores": null_matrix.astype(float).tolist(),
        "fold_count": len(splits),
        "gap_trials": GAP_TRIALS,
        "tested_trial_count": int(sum(len(value) for value in fold_test_indices)),
        "folds": split_details,
        "class_counts": {
            name: int(np.count_nonzero(label_values == name))
            for name in np.unique(label_values)
        },
        "chance_level": CHANCE_LEVEL,
    }


def _mean_response(
    epochs: np.ndarray,
    times: np.ndarray,
    *,
    seed: int = 42,
    permutations: int = PERMUTATION_COUNT,
) -> dict[str, object]:
    """Compute label-free ERP, GFP, per-timepoint baseline tests, and response bounds."""
    data = np.asarray(epochs, dtype=float)
    time_values = np.asarray(times, dtype=float)
    baseline = np.flatnonzero(
        (time_values >= -0.2 - 1e-9) & (time_values < -1e-9)
    )
    if baseline.size == 0:
        raise ValueError("The prespecified [-0.2, 0) response baseline is empty")
    corrected = data - data[:, :, baseline].mean(axis=2, keepdims=True)
    evoked = corrected.mean(axis=0)
    average_evoked = evoked.mean(axis=0)
    gfp = evoked.std(axis=0, ddof=1)
    trial_global_amplitude = corrected.mean(axis=1)
    positive = np.flatnonzero((time_values >= 0.0) & (time_values <= 1.0))
    p_values = np.ones(time_values.size, dtype=float)
    t_values = np.zeros(time_values.size, dtype=float)
    for index in positive:
        test = ttest_1samp(trial_global_amplitude[:, index], popmean=0.0)
        p_values[index] = float(test.pvalue)
        t_values[index] = float(test.statistic)
    significance = (p_values < 0.05) & (time_values >= 0.0)
    significant_runs = _contiguous_true_runs(significance, minimum_length=3)
    onset = float(time_values[significant_runs[0][0]]) if significant_runs else None
    post_indices = np.flatnonzero((time_values >= 0.0) & (time_values <= 1.0))
    peak_index = int(post_indices[np.argmax(np.abs(average_evoked[post_indices]))])
    peak_amplitude = float(average_evoked[peak_index])
    half_peak_mask = np.abs(average_evoked) >= 0.5 * abs(peak_amplitude)
    peak_run = next(
        (
            (start, end)
            for start, end in _contiguous_true_runs(half_peak_mask, minimum_length=1)
            if start <= peak_index < end
        ),
        (peak_index, peak_index + 1),
    )
    rng = np.random.default_rng(seed)
    null_peak = np.empty(permutations, dtype=float)
    for permutation_index in range(permutations):
        signs = rng.choice((-1.0, 1.0), size=data.shape[0])
        null_evoked = np.mean(corrected * signs[:, None, None], axis=0).mean(axis=0)
        null_peak[permutation_index] = float(
            np.max(np.abs(null_evoked[post_indices]))
        )
    cluster_threshold = float(t.ppf(0.975, data.shape[0] - 1))
    if np.any(np.abs(t_values[post_indices]) > cluster_threshold):
        cluster_statistic, response_clusters, cluster_p_values, _ = (
            mne.stats.permutation_cluster_1samp_test(
                trial_global_amplitude[:, post_indices],
                threshold=cluster_threshold,
                n_permutations=permutations,
                tail=0,
                out_type="mask",
                rng=np.random.default_rng(seed + 500),
                n_jobs=1,
                verbose=False,
            )
        )
    else:
        cluster_statistic = t_values[post_indices]
        response_clusters = []
        cluster_p_values = []
    cluster_rows = []
    for cluster, p_value in zip(response_clusters, cluster_p_values):
        if isinstance(cluster, tuple):
            cluster_mask = np.zeros(post_indices.size, dtype=bool)
            cluster_mask[cluster] = True
        else:
            cluster_mask = np.asarray(cluster, dtype=bool).reshape(-1)
        local_indices = np.flatnonzero(cluster_mask)
        if not local_indices.size:
            continue
        absolute_indices = post_indices[local_indices]
        cluster_rows.append(
            {
                "start_seconds": float(time_values[absolute_indices[0]]),
                "end_seconds": float(time_values[absolute_indices[-1]] + 1.0 / 64.0),
                "p_value": float(p_value),
                "maximum_absolute_t": float(
                    np.max(np.abs(cluster_statistic[cluster_mask]))
                ),
                "significant": bool(p_value < 0.05),
            }
        )
    return {
        "trial_count": int(data.shape[0]),
        "channel_count": int(data.shape[1]),
        "baseline_seconds": [-0.2, 0.0],
        "evoked_microvolts": (average_evoked * 1e6).astype(float).tolist(),
        "gfp_microvolts": (gfp * 1e6).astype(float).tolist(),
        "per_timepoint_t": t_values.astype(float).tolist(),
        "per_timepoint_p_uncorrected": p_values.astype(float).tolist(),
        "cluster_permutation_test": {
            "test": "two-sided one-sample cluster sign-flip permutation test",
            "permutation_count": permutations,
            "cluster_forming_alpha": 0.05,
            "clusters": cluster_rows,
        },
        "onset_latency_seconds": onset,
        "onset_criterion": (
            "First of at least three consecutive post-onset samples with "
            "uncorrected two-sided one-sample t-test p<0.05."
        ),
        "peak_latency_seconds": float(time_values[peak_index]),
        "peak_amplitude_microvolts": peak_amplitude * 1e6,
        "main_half_peak_window_seconds": [
            float(time_values[peak_run[0]]),
            float(time_values[min(peak_run[1] - 1, time_values.size - 1)]),
        ],
        "post_onset_peak_permutation_p": float(
            (1 + np.count_nonzero(null_peak >= abs(peak_amplitude)))
            / (permutations + 1)
        ),
        "permutation_count": permutations,
        "permutation_method": "Trial-wise sign flips of the label-free response.",
    }


def _contiguous_true_runs(
    mask: np.ndarray,
    *,
    minimum_length: int,
) -> list[tuple[int, int]]:
    """Return half-open index ranges of contiguous true samples."""
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 1 or minimum_length < 1:
        raise ValueError("Mask must be one-dimensional and minimum length positive")
    padded = np.concatenate(([False], values, [False])).astype(np.int8)
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start >= minimum_length
    ]


def _run_length(run: tuple[int, int]) -> int:
    """Return the sample count represented by a half-open index range."""
    return run[1] - run[0]


def _cluster_duration(cluster: dict[str, object]) -> float:
    """Return the duration of a cluster's selected time range in seconds."""
    return float(cluster["end_seconds"]) - float(cluster["start_seconds"])


def _group_cluster_test(
    participant_curves: np.ndarray,
    times: np.ndarray,
    *,
    seed: int = 42,
    window_seconds: float = WINDOW_SECONDS,
) -> dict[str, object]:
    """Run one-sided cluster permutation inference over participant accuracies."""
    values = np.asarray(participant_curves, dtype=float)
    time_values = np.asarray(times, dtype=float)
    if values.ndim != 2 or values.shape[1] != time_values.size or values.shape[0] < 3:
        raise ValueError("Cluster test needs at least three participant time curves")
    threshold = float(t.ppf(0.95, values.shape[0] - 1))
    observed = values - CHANCE_LEVEL
    standard_error = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    point_statistics = np.divide(
        values.mean(axis=0) - CHANCE_LEVEL,
        standard_error,
        out=np.zeros(time_values.size, dtype=float),
        where=standard_error > 0.0,
    )
    if np.any(point_statistics > threshold):
        statistic, clusters, p_values, _ = mne.stats.permutation_cluster_1samp_test(
            observed,
            threshold=threshold,
            n_permutations=PERMUTATION_COUNT,
            tail=1,
            out_type="mask",
            rng=np.random.default_rng(seed),
            n_jobs=1,
            verbose=False,
        )
    else:
        statistic = point_statistics
        clusters = []
        p_values = []
    cluster_rows = []
    for cluster, p_value in zip(clusters, p_values):
        if isinstance(cluster, tuple):
            mask = np.zeros(time_values.size, dtype=bool)
            mask[cluster] = True
        else:
            mask = np.asarray(cluster, dtype=bool).reshape(-1)
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            continue
        cluster_rows.append(
            {
                "start_index": int(indices[0]),
                "end_index_exclusive": int(indices[-1] + 1),
                "start_seconds": float(time_values[indices[0]]),
                "end_seconds": float(time_values[indices[-1]] + window_seconds),
                "p_value": float(p_value),
                "maximum_t": float(np.max(statistic[mask])),
                "significant": bool(p_value < 0.05),
            }
        )
    return {
        "participant_count": int(values.shape[0]),
        "chance_level": CHANCE_LEVEL,
        "test": "one-sided cluster-based one-sample sign-flip permutation test",
        "threshold_t": threshold,
        "permutation_count": PERMUTATION_COUNT,
        "cluster_forming_alpha": 0.05,
        "clusters": cluster_rows,
        "significant_clusters": [row for row in cluster_rows if row["significant"]],
        "observed_group_mean": values.mean(axis=0).astype(float).tolist(),
        "observed_group_t": np.asarray(statistic, dtype=float).tolist(),
    }


def _cluster_boundary_bootstrap(
    participant_curves: np.ndarray,
    times: np.ndarray,
    cluster: dict[str, object],
    *,
    seed: int = 42,
    window_seconds: float = WINDOW_SECONDS,
) -> dict[str, object]:
    """Bootstrap participant curves for conditional significant-cluster boundaries."""
    curves = np.asarray(participant_curves, dtype=float)
    time_values = np.asarray(times, dtype=float)
    start = int(cluster["start_index"])
    end = int(cluster["end_index_exclusive"])
    rng = np.random.default_rng(seed)
    boundaries: list[tuple[float, float]] = []
    for _ in range(BOOTSTRAP_COUNT):
        sampled = curves[rng.integers(0, curves.shape[0], size=curves.shape[0])]
        supported = sampled.mean(axis=0)[start:end] > CHANCE_LEVEL
        runs = _contiguous_true_runs(supported, minimum_length=1)
        if not runs:
            continue
        selected = max(runs, key=_run_length)
        boundaries.append(
            (
                float(time_values[start + selected[0]]),
                float(
                    time_values[min(start + selected[1] - 1, end - 1)]
                    + window_seconds
                ),
            )
        )
    if not boundaries:
        return {
            "start_seconds_95_percentile_ci": None,
            "end_seconds_95_percentile_ci": None,
            "bootstrap_count": BOOTSTRAP_COUNT,
            "bootstrap_detection_fraction": 0.0,
            "interpretation": "No bootstrap group curve exceeded chance in this cluster.",
        }
    boundary_array = np.asarray(boundaries)
    return {
        "start_seconds_95_percentile_ci": np.percentile(
            boundary_array[:, 0], [2.5, 97.5]
        ).astype(float).tolist(),
        "end_seconds_95_percentile_ci": np.percentile(
            boundary_array[:, 1], [2.5, 97.5]
        ).astype(float).tolist(),
        "bootstrap_count": BOOTSTRAP_COUNT,
        "bootstrap_detection_fraction": len(boundaries) / BOOTSTRAP_COUNT,
        "interpretation": (
            "Conditional percentile intervals among participant bootstrap "
            "replicates whose mean remained above chance within this observed "
            "cluster; descriptive with four development participants."
        ),
    }


def _participant_curves(
    session_results: dict[str, dict[str, object]],
    channel_set: str,
    model_name: str,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Average multiple session curves equally within each participant."""
    session_keys = sorted(session_results)
    first = session_results[session_keys[0]]["category"][channel_set][model_name]
    times = np.asarray(first["window_starts_seconds"], dtype=float)
    nulls: dict[str, list[np.ndarray]] = {}
    observed: dict[str, list[np.ndarray]] = {}
    for key in session_keys:
        report = session_results[key]
        participant = str(report["participant"])
        curve = report["category"][channel_set][model_name]
        if not np.array_equal(times, np.asarray(curve["window_starts_seconds"])):
            raise ValueError(f"Time grid mismatch in {key}/{channel_set}/{model_name}")
        observed.setdefault(participant, []).append(
            np.asarray(curve["balanced_accuracy"], dtype=float)
        )
        nulls.setdefault(participant, []).append(
            np.asarray(curve["permutation_null_scores"], dtype=float)
        )
    participant_names = sorted(observed)
    values = np.stack(
        [np.mean(observed[name], axis=0) for name in participant_names]
    )
    null_matrix = np.stack(
        [np.mean(nulls[name], axis=0) for name in participant_names]
    )
    return participant_names, values, null_matrix, times


def _plot_response(
    participant: str,
    session: str,
    times: np.ndarray,
    response: dict[str, object],
    output_path: Path,
) -> None:
    """Save pooled label-free evoked amplitude and GFP for one session."""
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.plot(times, response["evoked_microvolts"], label="Mean evoked potential")
    axis.set_ylabel("Mean amplitude (µV)")
    axis.set_xlabel("Time from picture marker (s)")
    axis.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    axis.set_xlim(-0.5, 1.0)
    axis.grid(alpha=0.2)
    gfp_axis = axis.twinx()
    gfp_axis.plot(
        times,
        response["gfp_microvolts"],
        color="tab:orange",
        alpha=0.8,
        label="Global field power",
    )
    gfp_axis.set_ylabel("Global field power (µV)")
    axis.set_title(f"{participant}/{session} perception: pooled ERP and GFP")
    lines, labels = axis.get_legend_handles_labels()
    extra_lines, extra_labels = gfp_axis.get_legend_handles_labels()
    axis.legend(lines + extra_lines, labels + extra_labels, loc="best")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_group_response(
    times: np.ndarray,
    summary: dict[str, object],
    output_path: Path,
) -> None:
    """Save participant-equal label-free ERP/GFP curves with bootstrap bands."""
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    evoked = np.asarray(summary["mean_evoked_microvolts"], dtype=float)
    evoked_ci = np.asarray(
        summary["evoked_95_percentile_ci_microvolts"], dtype=float
    )
    gfp = np.asarray(summary["mean_gfp_microvolts"], dtype=float)
    gfp_ci = np.asarray(summary["gfp_95_percentile_ci_microvolts"], dtype=float)
    axis.plot(times, evoked, color="tab:blue", label="Group mean ERP")
    axis.fill_between(
        times,
        evoked_ci[0],
        evoked_ci[1],
        color="tab:blue",
        alpha=0.18,
        label="ERP participant bootstrap 95% CI",
    )
    axis.set_ylabel("Mean evoked potential (µV)")
    axis.set_xlabel("Time from picture marker (s)")
    axis.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    axis.set_xlim(-0.5, 1.0)
    gfp_axis = axis.twinx()
    gfp_axis.plot(times, gfp, color="tab:orange", label="Group mean GFP")
    gfp_axis.fill_between(
        times,
        gfp_ci[0],
        gfp_ci[1],
        color="tab:orange",
        alpha=0.16,
        label="GFP participant bootstrap 95% CI",
    )
    gfp_axis.set_ylabel("Global field power (µV)")
    axis.set_title("Development participants: pooled perception ERP and GFP")
    lines, labels = axis.get_legend_handles_labels()
    extra_lines, extra_labels = gfp_axis.get_legend_handles_labels()
    axis.legend(lines + extra_lines, labels + extra_labels, fontsize=8, loc="best")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_session_category_curve(
    key: str,
    channel_set: str,
    model_name: str,
    curve: dict[str, object],
    output_path: Path,
) -> None:
    """Save one session's category accuracy and conditional permutation interval."""
    times = np.asarray(curve["window_starts_seconds"], dtype=float)
    observed = np.asarray(curve["balanced_accuracy"], dtype=float)
    null_low = np.asarray(curve["permutation_5th_percentile"], dtype=float)
    null_high = np.asarray(curve["permutation_95th_percentile"], dtype=float)
    null_mean = np.asarray(curve["permutation_null_mean"], dtype=float)
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.fill_between(
        times,
        null_low,
        null_high,
        color="0.75",
        alpha=0.35,
        label="Conditional permutation 5th-95th",
    )
    axis.plot(times, null_mean, color="0.45", linestyle=":", label="Null mean")
    axis.plot(times, observed, color="tab:blue", linewidth=1.5, label="Observed")
    axis.axhline(CHANCE_LEVEL, color="tab:red", linestyle="--", label="Chance (1/3)")
    axis.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    axis.axvspan(-0.5, 0.0, color="tab:blue", alpha=0.06, label="Pre-stimulus control")
    axis.set_xlim(-0.5, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Time from picture marker (s)")
    axis.set_ylabel("Balanced accuracy")
    axis.set_title(f"{key} perception categories: {channel_set}, {model_name}")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_curves(
    name: str,
    participant_names: Sequence[str],
    participant_curves: np.ndarray,
    times: np.ndarray,
    group_null_curves: np.ndarray,
    output_path: Path,
    *,
    chance: float,
    y_label: str,
    cluster: dict[str, object] | None = None,
) -> None:
    """Save individual and group time curves with null bands and cluster marks."""
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for participant, curve in zip(participant_names, participant_curves):
        axis.plot(times, curve, alpha=0.55, linewidth=1.0, label=participant)
    group_mean = participant_curves.mean(axis=0)
    null_mean = group_null_curves.mean(axis=0)
    null_low, null_high = np.percentile(group_null_curves, [5, 95], axis=0)
    axis.fill_between(
        times,
        null_low,
        null_high,
        color="0.75",
        alpha=0.35,
        label="Permutation null 5th-95th",
    )
    rng = np.random.default_rng(42)
    bootstrap_indices = rng.integers(
        0,
        participant_curves.shape[0],
        size=(BOOTSTRAP_COUNT, participant_curves.shape[0]),
    )
    bootstrap_group = participant_curves[bootstrap_indices].mean(axis=1)
    group_low, group_high = np.percentile(bootstrap_group, [2.5, 97.5], axis=0)
    axis.fill_between(
        times,
        group_low,
        group_high,
        color="tab:blue",
        alpha=0.12,
        label="Group bootstrap 95% CI",
    )
    axis.plot(
        times,
        null_mean,
        color="0.45",
        linestyle=":",
        label="Permutation null mean",
    )
    axis.plot(times, group_mean, color="black", linewidth=2.2, label="Group mean")
    axis.axhline(chance, color="tab:red", linestyle="--", label=f"Chance ({chance:.3f})")
    axis.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    axis.axvspan(-0.5, 0.0, color="tab:blue", alpha=0.06, label="Pre-stimulus")
    if cluster is not None and cluster["significant"]:
        axis.axvspan(
            float(cluster["start_seconds"]),
            float(cluster["end_seconds"]),
            color="gold",
            alpha=0.2,
            label=f"Cluster p={float(cluster['p_value']):.3f}",
        )
    axis.set_xlim(-0.5, 1.0)
    axis.set_xlabel("Time from picture marker (s)")
    axis.set_ylabel(y_label)
    axis.set_title(name)
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2, loc="best")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_binary_curves(
    session_results: dict[str, dict[str, object]],
    output_path: Path,
    *,
    channel_set: str,
) -> None:
    """Save session-level time-resolved paired baseline/stimulus controls."""
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    participant_curves: dict[str, list[np.ndarray]] = {}
    curve_times = None
    for key, report in sorted(session_results.items()):
        curve = report["binary"][channel_set]
        curve_times = np.asarray(curve["window_starts_seconds"], dtype=float)
        participant_curves.setdefault(str(report["participant"]), []).append(
            np.asarray(curve["balanced_accuracy"], dtype=float)
        )
        axis.plot(
            curve_times,
            curve["balanced_accuracy"],
            linewidth=1.0,
            alpha=0.7,
            label=key,
        )
    if curve_times is None:
        raise ValueError("No binary response curves were available to plot")
    participant_names = sorted(participant_curves)
    participant_values = np.stack(
        [
            np.mean(participant_curves[name], axis=0)
            for name in participant_names
        ]
    )
    axis.plot(
        curve_times,
        participant_values.mean(axis=0),
        color="black",
        linewidth=2.2,
        label="Participant-equal group mean",
    )
    rng = np.random.default_rng(42)
    bootstrap = participant_values[
        rng.integers(
            0,
            len(participant_names),
            size=(BOOTSTRAP_COUNT, len(participant_names)),
        )
    ].mean(axis=1)
    low, high = np.percentile(bootstrap, [2.5, 97.5], axis=0)
    axis.fill_between(
        curve_times,
        low,
        high,
        color="tab:blue",
        alpha=0.12,
        label="Group bootstrap 95% CI",
    )
    axis.axhline(0.5, color="black", linestyle="--", label="Binary chance (0.50)")
    axis.axvline(0.0, color="0.4", linestyle=":")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Stimulus window start time (s)")
    axis.set_ylabel("Balanced accuracy")
    axis.set_title(
        f"Perception: time-resolved baseline vs picture control "
        f"({channel_set}; {WINDOW_SAMPLES} samples, "
        f"{WINDOW_SECONDS * 1000:.0f} ms)"
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _response_group_summary(
    sessions: dict[str, dict[str, object]],
    times: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, object]:
    """Compute participant-equal label-free ERP/GFP curves and bootstrap intervals."""
    participant_values: dict[str, list[np.ndarray]] = {}
    participant_gfp: dict[str, list[np.ndarray]] = {}
    for report in sessions.values():
        participant = str(report["participant"])
        response = report["response"]["posterior"]
        participant_values.setdefault(participant, []).append(
            np.asarray(response["evoked_microvolts"], dtype=float)
        )
        participant_gfp.setdefault(participant, []).append(
            np.asarray(response["gfp_microvolts"], dtype=float)
        )
    names = sorted(participant_values)
    curves = np.stack([np.mean(participant_values[name], axis=0) for name in names])
    gfp_curves = np.stack([np.mean(participant_gfp[name], axis=0) for name in names])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(names), size=(BOOTSTRAP_COUNT, len(names)))
    evoked_bootstrap = curves[indices].mean(axis=1)
    gfp_bootstrap = gfp_curves[indices].mean(axis=1)
    positive = np.flatnonzero((times >= 0.0) & (times <= 1.0))
    group_evoked = curves.mean(axis=0)
    peak_index = int(positive[np.argmax(np.abs(group_evoked[positive]))])
    peak_half_mask = np.abs(group_evoked) >= 0.5 * abs(group_evoked[peak_index])
    peak_run = next(
        (
            run
            for run in _contiguous_true_runs(peak_half_mask, minimum_length=1)
            if run[0] <= peak_index < run[1]
        ),
        (peak_index, peak_index + 1),
    )
    significant = (times >= 0.0) & (times <= 1.0)
    p_values = np.ones(times.size, dtype=float)
    for index in np.flatnonzero(significant):
        result = ttest_1samp(curves[:, index], popmean=0.0)
        p_values[index] = float(result.pvalue)
    runs = _contiguous_true_runs((p_values < 0.05) & significant, minimum_length=3)
    bootstrap_peak_times = []
    bootstrap_window_starts = []
    bootstrap_window_ends = []
    for bootstrap_curve in evoked_bootstrap:
        bootstrap_peak = int(
            positive[np.argmax(np.abs(bootstrap_curve[positive]))]
        )
        bootstrap_peak_times.append(float(times[bootstrap_peak]))
        bootstrap_mask = (
            np.abs(bootstrap_curve) >= 0.5 * abs(bootstrap_curve[bootstrap_peak])
        )
        bootstrap_run = next(
            (
                run
                for run in _contiguous_true_runs(bootstrap_mask, minimum_length=1)
                if run[0] <= bootstrap_peak < run[1]
            ),
            (bootstrap_peak, bootstrap_peak + 1),
        )
        bootstrap_window_starts.append(float(times[bootstrap_run[0]]))
        bootstrap_window_ends.append(
            float(times[min(bootstrap_run[1] - 1, times.size - 1)])
        )
    onset_by_participant: dict[str, list[float]] = {}
    for report in sessions.values():
        participant = str(report["participant"])
        onset = report["response"]["posterior"]["onset_latency_seconds"]
        if onset is not None:
            onset_by_participant.setdefault(participant, []).append(float(onset))
    onset_values = np.asarray(
        [
            np.mean(onset_by_participant[name])
            for name in sorted(onset_by_participant)
        ],
        dtype=float,
    )
    onset_indices = rng.integers(
        0,
        onset_values.size,
        size=(BOOTSTRAP_COUNT, onset_values.size),
    )
    onset_bootstrap = onset_values[onset_indices].mean(axis=1)
    return {
        "participants": names,
        "participant_count": len(names),
        "mean_evoked_microvolts": group_evoked.astype(float).tolist(),
        "evoked_95_percentile_ci_microvolts": np.percentile(
            evoked_bootstrap, [2.5, 97.5], axis=0
        ).astype(float).tolist(),
        "mean_gfp_microvolts": gfp_curves.mean(axis=0).astype(float).tolist(),
        "gfp_95_percentile_ci_microvolts": np.percentile(
            gfp_bootstrap, [2.5, 97.5], axis=0
        ).astype(float).tolist(),
        "onset_latency_seconds": (
            float(times[runs[0][0]]) if runs else None
        ),
        "peak_latency_seconds": float(times[peak_index]),
        "peak_latency_bootstrap_95_ci_seconds": np.percentile(
            bootstrap_peak_times, [2.5, 97.5]
        ).astype(float).tolist(),
        "peak_amplitude_microvolts": float(group_evoked[peak_index]),
        "main_half_peak_window_seconds": [
            float(times[peak_run[0]]),
            float(times[min(peak_run[1] - 1, times.size - 1)]),
        ],
        "main_half_peak_window_start_bootstrap_95_ci_seconds": np.percentile(
            bootstrap_window_starts, [2.5, 97.5]
        ).astype(float).tolist(),
        "main_half_peak_window_end_bootstrap_95_ci_seconds": np.percentile(
            bootstrap_window_ends, [2.5, 97.5]
        ).astype(float).tolist(),
        "mean_participant_onset_latency_seconds": float(onset_values.mean()),
        "mean_participant_onset_bootstrap_95_ci_seconds": np.percentile(
            onset_bootstrap, [2.5, 97.5]
        ).astype(float).tolist(),
        "participant_onset_latencies_seconds": {
            str(report["participant"]) + "/" + str(report["session"]): report[
                "response"
            ]["posterior"]["onset_latency_seconds"]
            for report in sessions.values()
        },
    }


def _evaluate_fixed_window(
    cache: SessionCache,
    channel_set: str,
    model_name: str,
    start_seconds: float,
    end_seconds: float,
    *,
    seed: int = 42,
) -> dict[str, object]:
    """Evaluate one fixed window using only fold-local training and fixed blocked folds."""
    labels = np.asarray(cache.perception_labels, dtype=str)
    times = np.asarray(cache.perception_times, dtype=float)
    indices = _channel_indices(cache, channel_set)
    sample_indices = np.flatnonzero(
        (times >= start_seconds - 1e-9) & (times < end_seconds - 1e-9)
    )
    if sample_indices.size < 3:
        raise ValueError("Fixed evaluation window contains fewer than three samples")
    features = cache.perception_epochs[:, indices, :][:, :, sample_indices].mean(axis=2)
    splits = _time_block_splits(
        labels,
        n_splits=5,
        min_test_per_class=5,
        gap_trials=GAP_TRIALS,
        seed=seed,
    )
    fold_scores = []
    fold_details = []
    for fold_index, (train_indices, test_indices, block_start, block_end) in enumerate(splits):
        balanced_train = balanced_training_indices(
            labels,
            train_indices,
            seed=seed + fold_index,
        )
        estimator = _classifier(model_name, seed + fold_index)
        estimator.fit(features[balanced_train], labels[balanced_train])
        predictions = estimator.predict(features[test_indices])
        fold_scores.append(
            float(balanced_accuracy_score(labels[test_indices], predictions))
        )
        fold_details.append(
            {
                "fold": fold_index + 1,
                "test_block_start": int(block_start),
                "test_block_end": int(block_end),
                "train_indices": balanced_train.tolist(),
                "test_indices": test_indices.tolist(),
                "test_class_counts": {
                    name: int(np.count_nonzero(labels[test_indices] == name))
                    for name in np.unique(labels)
                },
            }
        )
    return {
        "participant": cache.participant,
        "session": cache.session,
        "channel_set": channel_set,
        "model": model_name,
        "window_seconds": [start_seconds, end_seconds],
        "balanced_accuracy": float(np.mean(fold_scores)),
        "fold_balanced_accuracy": fold_scores,
        "fold_count": len(splits),
        "gap_trials": GAP_TRIALS,
        "class_counts": {
            name: int(np.count_nonzero(labels == name)) for name in np.unique(labels)
        },
        "folds": fold_details,
    }


def _lopo_window_validation(
    caches: dict[str, list[SessionCache]],
    participant_curves: np.ndarray,
    participant_names: Sequence[str],
    times: np.ndarray,
    *,
    channel_set: str,
    model_name: str,
    all_data_cluster: dict[str, object] | None,
    seed: int = 42,
) -> dict[str, object]:
    """Derive a category cluster without each held-out participant and score its fixed window."""
    results = []
    for heldout_index, heldout in enumerate(participant_names):
        training_indices = [
            index for index in range(len(participant_names)) if index != heldout_index
        ]
        training_curves = participant_curves[training_indices]
        training_cluster_test = _group_cluster_test(
            training_curves,
            times,
            seed=seed + 100 + heldout_index,
        )
        significant = [
            row
            for row in training_cluster_test["significant_clusters"]
            if float(row["start_seconds"]) >= 0.0
        ]
        chosen = max(
            significant,
            key=_cluster_duration,
            default=None,
        )
        if chosen is None:
            results.append(
                {
                    "heldout_participant": heldout,
                    "training_participants": [
                        participant_names[index] for index in training_indices
                    ],
                    "derived_window": None,
                    "heldout_accuracy": None,
                    "status": "No significant training-participant cluster; no window selected.",
                    "training_cluster_test": training_cluster_test,
                }
            )
            continue
        start = float(chosen["start_seconds"])
        end = float(chosen["end_seconds"])
        session_reports = [
            _evaluate_fixed_window(
                cache,
                channel_set,
                model_name,
                start,
                end,
                seed=seed,
            )
            for cache in caches[heldout]
        ]
        matched_pre_start = -(end - start)
        pre_session_reports = [
            _evaluate_fixed_window(
                cache,
                channel_set,
                model_name,
                matched_pre_start,
                0.0,
                seed=seed,
            )
            for cache in caches[heldout]
        ]
        heldout_post_score = float(
            np.mean([row["balanced_accuracy"] for row in session_reports])
        )
        heldout_pre_score = float(
            np.mean([row["balanced_accuracy"] for row in pre_session_reports])
        )
        results.append(
            {
                "heldout_participant": heldout,
                "training_participants": [
                    participant_names[index] for index in training_indices
                ],
                "derived_window": {
                    "start_seconds": start,
                    "end_seconds": end,
                    "cluster_p_value": float(chosen["p_value"]),
                },
                "heldout_accuracy": heldout_post_score,
                "matched_pre_stimulus_accuracy": heldout_pre_score,
                "post_minus_pre_accuracy": heldout_post_score - heldout_pre_score,
                "session_results": session_reports,
                "matched_pre_session_results": pre_session_reports,
                "status": "Window derived without held-out participant.",
                "training_cluster_test": training_cluster_test,
            }
        )
    all_data_result = None
    if all_data_cluster is not None:
        all_start = float(all_data_cluster["start_seconds"])
        all_end = float(all_data_cluster["end_seconds"])
        all_data_scores = [
            float(
                np.mean(
                    [
                        _evaluate_fixed_window(
                            cache,
                            channel_set,
                            model_name,
                            all_start,
                            all_end,
                            seed=seed,
                        )["balanced_accuracy"]
                        for cache in caches[participant]
                    ]
                )
            )
            for participant in participant_names
        ]
        all_pre_scores = [
            float(
                np.mean(
                    [
                        _evaluate_fixed_window(
                            cache,
                            channel_set,
                            model_name,
                            -(all_end - all_start),
                            0.0,
                            seed=seed,
                        )["balanced_accuracy"]
                        for cache in caches[participant]
                    ]
                )
            )
            for participant in participant_names
        ]
        all_differences = np.asarray(all_data_scores) - np.asarray(all_pre_scores)
        all_data_result = {
            "window": [all_start, all_end],
            "participant_scores": dict(zip(participant_names, all_data_scores)),
            "participant_mean": float(np.mean(all_data_scores)),
            "matched_pre_stimulus_scores": dict(
                zip(participant_names, all_pre_scores)
            ),
            "post_minus_pre_scores": dict(
                zip(participant_names, all_differences.astype(float).tolist())
            ),
            "post_minus_pre_mean": float(all_differences.mean()),
            "post_minus_pre_bootstrap_95_ci": _bootstrap_lopo_differences(
                [
                    {"post_minus_pre_accuracy": float(value)}
                    for value in all_differences
                ],
                seed=seed,
            )["bootstrap_95_percentile_ci"],
            "warning": "Selected using all four participants; in-sample descriptive comparator.",
        }
    return {
        "channel_set": channel_set,
        "model": model_name,
        "participant_count": len(participant_names),
        "heldout_results": results,
        "heldout_post_minus_pre_summary": _bootstrap_lopo_differences(
            results, seed=seed
        ),
        "all_data_selected_window_comparator": all_data_result,
    }


def _bootstrap_lopo_differences(
    results: Sequence[dict[str, object]],
    *,
    seed: int,
) -> dict[str, object]:
    """Summarize held-out participant differences with a participant bootstrap."""
    valid = [
        float(row["post_minus_pre_accuracy"])
        for row in results
        if row.get("post_minus_pre_accuracy") is not None
    ]
    if not valid:
        return {
            "participant_count": 0,
            "mean_difference": None,
            "bootstrap_95_percentile_ci": None,
        }
    values = np.asarray(valid, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(BOOTSTRAP_COUNT, values.size))
    bootstrap_means = values[indices].mean(axis=1)
    return {
        "participant_count": int(values.size),
        "participant_differences": values.astype(float).tolist(),
        "mean_difference": float(values.mean()),
        "bootstrap_95_percentile_ci": np.percentile(
            bootstrap_means, [2.5, 97.5]
        ).astype(float).tolist(),
    }


def _plot_lopo_windows(
    result: dict[str, object],
    output_path: Path,
    *,
    title: str = "Leave-one-participant-out category window",
) -> None:
    """Plot leave-one-participant-out selected windows and held-out accuracies."""
    rows = result["heldout_results"]
    valid = [row for row in rows if row["derived_window"] is not None]
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    if valid:
        names = [str(row["heldout_participant"]) for row in valid]
        starts = [float(row["derived_window"]["start_seconds"]) for row in valid]
        ends = [float(row["derived_window"]["end_seconds"]) for row in valid]
        positions = np.arange(len(valid))
        axes[0].hlines(positions, starts, ends, color="tab:blue", linewidth=4)
        axes[0].set_yticks(positions, names)
        axes[0].set_ylabel("Held-out participant")
        axes[0].set_xlabel("Window derived from other participants (s)")
        axes[0].set_title(title)
        accuracies = [float(row["heldout_accuracy"]) for row in valid]
        axes[1].bar(names, accuracies, color="tab:blue", alpha=0.8)
        axes[1].axhline(CHANCE_LEVEL, color="tab:red", linestyle="--")
        comparator = result.get("all_data_selected_window_comparator")
        if comparator is not None:
            axes[1].axhline(
                float(comparator["participant_mean"]),
                color="black",
                linestyle=":",
                label="All-data selected window mean",
            )
            axes[1].legend(fontsize=8)
        axes[1].set_ylabel("Held-out balanced accuracy")
        axes[1].set_ylim(0.0, 1.0)
        axes[1].set_title("Fixed-window held-out perception results")
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "No leave-one-participant-out training split\n"
                "contained a significant category cluster.",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_axis_off()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _derive_response_window(
    response_curves: np.ndarray,
    times: np.ndarray,
) -> tuple[float, float]:
    """Derive a half-peak response range from a label-free group mean."""
    curves = np.asarray(response_curves, dtype=float)
    if curves.ndim != 2 or curves.shape[1] != len(times):
        raise ValueError("Response curves must be participants x aligned time")
    group_curve = curves.mean(axis=0)
    post_indices = np.flatnonzero((times >= 0.0) & (times <= 1.0))
    peak_index = int(post_indices[np.argmax(np.abs(group_curve[post_indices]))])
    peak_amplitude = abs(float(group_curve[peak_index]))
    if peak_amplitude == 0.0:
        raise ValueError("Label-free response has no non-zero post-onset peak")
    response_mask = np.abs(group_curve) >= 0.5 * peak_amplitude
    response_run = next(
        (
            run
            for run in _contiguous_true_runs(response_mask, minimum_length=1)
            if run[0] <= peak_index < run[1]
        ),
        (peak_index, peak_index + 1),
    )
    window_start = max(0.0, float(times[response_run[0]]))
    window_end = float(times[min(response_run[1] - 1, len(times) - 1)] + 1.0 / 64.0)
    if window_end - window_start < 3.0 / 64.0:
        window_end = window_start + 3.0 / 64.0
    if window_end > 1.0:
        window_end = 1.0
    return window_start, window_end


def _lopo_response_window_validation(
    caches: dict[str, list[SessionCache]],
    session_results: dict[str, dict[str, object]],
    participant_names: Sequence[str],
    times: np.ndarray,
    *,
    channel_set: str,
    model_name: str,
    seed: int,
) -> dict[str, object]:
    """Derive a label-free response range from other participants and evaluate the held-out person."""
    results = []
    for heldout in participant_names:
        training_names = [
            participant for participant in participant_names if participant != heldout
        ]
        response_key = "gfp_microvolts" if channel_set == "all" else "evoked_microvolts"
        training_curves = []
        for participant in training_names:
            session_curves = [
                np.asarray(report["response"][channel_set][response_key], dtype=float)
                for report in session_results.values()
                if report["participant"] == participant
            ]
            training_curves.append(np.mean(session_curves, axis=0))
        window_start, window_end = _derive_response_window(
            np.stack(training_curves),
            times,
        )
        post = [
            _evaluate_fixed_window(
                cache,
                channel_set,
                model_name,
                window_start,
                window_end,
                seed=seed,
            )
            for cache in caches[heldout]
        ]
        duration = window_end - window_start
        pre = [
            _evaluate_fixed_window(
                cache,
                channel_set,
                model_name,
                -duration,
                0.0,
                seed=seed,
            )
            for cache in caches[heldout]
        ]
        post_score = float(np.mean([row["balanced_accuracy"] for row in post]))
        pre_score = float(np.mean([row["balanced_accuracy"] for row in pre]))
        results.append(
            {
                "heldout_participant": heldout,
                "training_participants": training_names,
                "derived_label_free_window": [window_start, window_end],
                "heldout_post_accuracy": post_score,
                "matched_pre_accuracy": pre_score,
                "post_minus_pre_accuracy": post_score - pre_score,
                "post_session_results": post,
                "pre_session_results": pre,
            }
        )
    response_key = "gfp_microvolts" if channel_set == "all" else "evoked_microvolts"
    all_data_curves = []
    for participant in participant_names:
        participant_sessions = [
            np.asarray(report["response"][channel_set][response_key], dtype=float)
            for report in session_results.values()
            if report["participant"] == participant
        ]
        all_data_curves.append(np.mean(participant_sessions, axis=0))
    all_data_window = _derive_response_window(np.stack(all_data_curves), times)
    all_post = [
        _evaluate_fixed_window(
            cache,
            channel_set,
            model_name,
            all_data_window[0],
            all_data_window[1],
            seed=seed,
        )
        for participant in participant_names
        for cache in caches[participant]
    ]
    all_pre = [
        _evaluate_fixed_window(
            cache,
            channel_set,
            model_name,
            -(all_data_window[1] - all_data_window[0]),
            0.0,
            seed=seed,
        )
        for participant in participant_names
        for cache in caches[participant]
    ]
    participant_post = {
        participant: float(
            np.mean(
                [
                    row["balanced_accuracy"]
                    for row in all_post
                    if row["participant"] == participant
                ]
            )
        )
        for participant in participant_names
    }
    participant_pre = {
        participant: float(
            np.mean(
                [
                    row["balanced_accuracy"]
                    for row in all_pre
                    if row["participant"] == participant
                ]
            )
        )
        for participant in participant_names
    }
    participant_differences = {
        participant: participant_post[participant] - participant_pre[participant]
        for participant in participant_names
    }
    start_values = [row["derived_label_free_window"][0] for row in results]
    end_values = [row["derived_label_free_window"][1] for row in results]
    return {
        "channel_set": channel_set,
        "model": model_name,
        "window_source": (
            "Leave-one-participant-out label-free ERP half-peak window; "
            "all-channel secondary uses GFP."
        ),
        "heldout_results": results,
        "leave_one_participant_out_window_spread": {
            "start_seconds_min_max": [float(min(start_values)), float(max(start_values))],
            "end_seconds_min_max": [float(min(end_values)), float(max(end_values))],
        },
        "all_data_selected_window_comparator": {
            "window": list(all_data_window),
            "participant_post_accuracy": participant_post,
            "participant_pre_accuracy": participant_pre,
            "participant_post_minus_pre": participant_differences,
            "participant_mean_post_accuracy": float(
                np.mean(list(participant_post.values()))
            ),
            "participant_mean_post_minus_pre": float(
                np.mean(list(participant_differences.values()))
            ),
            "warning": (
                "The response window was estimated using all development "
                "participants; this comparator is in-sample."
            ),
        },
        "post_minus_pre_summary": _bootstrap_lopo_differences(
            [
                {"post_minus_pre_accuracy": row["post_minus_pre_accuracy"]}
                for row in results
            ],
            seed=seed,
        ),
    }


def run_response_window_analysis(
    repository_root: Path,
    *,
    cache_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Run v2-guarded development-only label-free and category time courses."""
    repository_root = Path(repository_root).resolve()
    from .locking import ANALYSIS_PLAN_TAG, require_analysis_plan_lock

    require_analysis_plan_lock(repository_root)
    cache_dir = Path(
        cache_dir
        or repository_root / "data" / "cache" / "ds004306" / "time_domain_v1"
    )
    output_dir = Path(
        output_dir or repository_root / "docs" / "response_window_figures"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    caches: dict[str, list[SessionCache]] = {}
    results: dict[str, dict[str, object]] = {}
    shared_times: np.ndarray | None = None
    for session_index, (participant, session) in enumerate(DEVELOPMENT_SESSIONS):
        key = f"{participant}/{session}"
        session_seed = seed + session_index * 1000
        _, _, source_files = _source_files(
            repository_root / "data" / "ds004306", participant, session
        )
        if not source_files:
            raise FileNotFoundError(f"No development FIF derivative found for {key}")
        cache = _load_cache(cache_dir / f"{participant}_{session}.npz")
        if (cache.participant, cache.session) != (participant, session):
            raise ValueError(f"Cache identity mismatch for {key}")
        times = np.asarray(cache.perception_times, dtype=float)
        if shared_times is None:
            shared_times = times
        elif not np.array_equal(shared_times, times):
            raise ValueError(f"Development time-axis mismatch for {key}")
        caches.setdefault(participant, []).append(cache)
        session_report: dict[str, object] = {
            "participant": participant,
            "session": session,
            "task": "perception",
            "trial_count": int(len(cache.perception_labels)),
            "class_counts": {
                name: int(np.count_nonzero(cache.perception_labels == name))
                for name in sorted(set(np.asarray(cache.perception_labels).tolist()))
            },
            "fold_design": {
                "n_splits": "up to 5 class-balanced contiguous trial blocks",
                "gap_trials": GAP_TRIALS,
                "seed": session_seed,
            },
            "channel_sets": {},
            "response": {},
            "binary": {},
            "category": {},
        }
        for channel_set in CHANNEL_SETS:
            indices = _channel_indices(cache, channel_set)
            selected = cache.perception_epochs[:, indices, :]
            response = _mean_response(selected, times, seed=session_seed)
            session_report["response"][channel_set] = response
            session_report["channel_sets"][channel_set] = {
                "channel_count": len(indices),
                "channels": [
                    cache.channel_names[index] for index in indices
                ],
            }
            _plot_response(
                participant,
                session,
                times,
                response,
                output_dir / f"response_{participant}_{session}_{channel_set}.png",
            )
            binary = time_resolved_binary_control(
                selected,
                times,
                seed=session_seed,
            )
            session_report["binary"][channel_set] = binary
            session_report["category"][channel_set] = {}
            for model_index, model_name in enumerate(MODELS):
                model_seed = session_seed + model_index * 100
                category_curve = time_resolved_category_curve(
                    selected,
                    cache.perception_labels,
                    times,
                    model_name=model_name,
                    seed=model_seed,
                )
                session_report["category"][channel_set][model_name] = category_curve
                _plot_session_category_curve(
                    key,
                    channel_set,
                    model_name,
                    category_curve,
                    output_dir
                    / f"category_{participant}_{session}_{channel_set}_{model_name}.png",
                )
        results[key] = session_report

    if shared_times is None:
        raise ValueError("No fixed development sessions were evaluated")
    response_group = _response_group_summary(results, shared_times, seed=seed)
    _plot_group_response(
        shared_times,
        response_group,
        output_dir / "response_group_posterior.png",
    )
    clusters: dict[str, dict[str, object]] = {}
    lopo: dict[str, object] = {}
    group_curves: dict[str, object] = {}
    for channel_set in CHANNEL_SETS:
        for model_name in MODELS:
            names, curves, nulls, curve_times = _participant_curves(
                results,
                channel_set,
                model_name,
            )
            cluster = _group_cluster_test(curves, curve_times, seed=seed)
            for significant_cluster in cluster["significant_clusters"]:
                significant_cluster["boundary_bootstrap"] = _cluster_boundary_bootstrap(
                    curves,
                    curve_times,
                    significant_cluster,
                    seed=seed,
                    window_seconds=WINDOW_SECONDS,
                )
            key = f"{channel_set}/{model_name}"
            clusters[key] = cluster
            group_curves[key] = {
                "participant_names": names,
                "participant_scores": curves.astype(float).tolist(),
                "participant_count": len(names),
                "times_seconds": curve_times.astype(float).tolist(),
                "group_mean": curves.mean(axis=0).astype(float).tolist(),
                "group_bootstrap_95_ci": np.percentile(
                    curves[
                        np.random.default_rng(seed).integers(
                            0,
                            len(names),
                            size=(BOOTSTRAP_COUNT, len(names)),
                        )
                    ].mean(axis=1),
                    [2.5, 97.5],
                    axis=0,
                ).astype(float).tolist(),
                "group_permutation_mean": nulls.mean(axis=0).mean(axis=0).astype(float).tolist(),
                "group_permutation_5th_percentile": np.percentile(
                    nulls.mean(axis=0), 5, axis=0
                ).astype(float).tolist(),
                "group_permutation_95th_percentile": np.percentile(
                    nulls.mean(axis=0), 95, axis=0
                ).astype(float).tolist(),
                "chance_level": CHANCE_LEVEL,
            }
            post_clusters = [
                row
                for row in cluster["significant_clusters"]
                if float(row["start_seconds"]) >= 0.0
            ]
            plotted_cluster = max(
                post_clusters,
                key=_cluster_duration,
                default=None,
            )
            _plot_curves(
                f"Perception categories: {channel_set} channels, {model_name}",
                names,
                curves,
                curve_times,
                nulls.mean(axis=0),
                output_dir / f"categories_{channel_set}_{model_name}.png",
                chance=CHANCE_LEVEL,
                y_label="Balanced accuracy",
                cluster=plotted_cluster,
            )
            lopo[key] = _lopo_window_validation(
                caches,
                curves,
                names,
                curve_times,
                channel_set=channel_set,
                model_name=model_name,
                all_data_cluster=plotted_cluster,
                seed=seed,
            )
            response_lopo = _lopo_response_window_validation(
                caches,
                results,
                names,
                shared_times,
                channel_set=channel_set,
                model_name=model_name,
                seed=seed,
            )
            lopo[f"{key}/label_free_response"] = response_lopo
            _plot_lopo_windows(
                lopo[key],
                output_dir / f"lopo_window_{channel_set}_{model_name}.png",
            )
            _plot_lopo_windows(
                {
                    "heldout_results": [
                        {
                            "heldout_participant": row["heldout_participant"],
                            "derived_window": {
                                "start_seconds": row["derived_label_free_window"][0],
                                "end_seconds": row["derived_label_free_window"][1],
                            },
                            "heldout_accuracy": row["heldout_post_accuracy"],
                        }
                        for row in response_lopo["heldout_results"]
                    ],
                    "all_data_selected_window_comparator": {
                        "participant_mean": response_lopo[
                            "all_data_selected_window_comparator"
                        ]["participant_mean_post_accuracy"]
                    },
                },
                output_dir
                / f"lopo_response_window_{channel_set}_{model_name}.png",
                title="LOPO label-free response window",
            )

    for channel_set in CHANNEL_SETS:
        _plot_binary_curves(
            results,
            output_dir / f"time_resolved_binary_{channel_set}.png",
            channel_set=channel_set,
        )
    response_group["bootstrap_participant_count"] = len(
        response_group["participants"]
    )
    report: dict[str, object] = {
        "analysis": "development-only time-resolved response window study",
        "plan_tag": ANALYSIS_PLAN_TAG,
        "dataset": "OpenNeuro ds004306 v1.0.1",
        "task": "perception",
        "development_sessions": [f"{p}/{s}" for p, s in DEVELOPMENT_SESSIONS],
        "development_participants": list(DEVELOPMENT_PARTICIPANTS),
        "confirmatory_data_accessed": False,
        "synthetic_analysis_data_used": False,
        "h1_or_h2_search_run": False,
        "seed": seed,
        "window_samples": WINDOW_SAMPLES,
        "window_seconds": WINDOW_SECONDS,
        "fold_design": {
            "n_splits": "up to 5 class-balanced contiguous trial blocks",
            "minimum_test_trials_per_class": 5,
            "gap_trials": GAP_TRIALS,
            "preprocessing": "Fold-local StandardScaler; training trials class-balanced.",
        },
        "permutation_count": PERMUTATION_COUNT,
        "bootstrap_count": BOOTSTRAP_COUNT,
        "primary_channel_set": "posterior",
        "secondary_channel_set": "all",
        "sessions": results,
        "group_label_free_response": response_group,
        "group_curves": group_curves,
        "cluster_tests": clusters,
        "leave_one_participant_out": lopo,
        "matched_pre_post": {
            "baseline_window_seconds": [-WINDOW_SECONDS, 0.0],
            "note": (
                "Each leave-one-participant-out held-out estimate includes the "
                "difference between its derived post-window score and an "
                "equal-duration pre-stimulus window ending at zero."
            ),
        },
        "figure_directory": str(output_dir),
    }
    report_path = output_dir / "response_window_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run the guarded development-only response-window analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze time-resolved perception response and category windows."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    report = run_response_window_analysis(
        args.repository_root,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "plan_tag": report["plan_tag"],
                "development_sessions": report["development_sessions"],
                "confirmatory_data_accessed": report["confirmatory_data_accessed"],
                "h1_or_h2_search_run": report["h1_or_h2_search_run"],
                "report_json": str(
                    Path(report["figure_directory"]) / "response_window_results.json"
                ),
                "cluster_tests": {
                    key: value["significant_clusters"]
                    for key, value in report["cluster_tests"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
