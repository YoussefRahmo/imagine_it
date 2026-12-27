"""Leakage-aware synthetic and dataset evaluation utilities."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut


@dataclass(frozen=True)
class FoldReport:
    """Hold the predictions and ground truth for one held-out fold."""

    fold_name: str
    y_true: np.ndarray
    y_pred: np.ndarray


def balanced_contiguous_splits(
    labels: Sequence[str],
    *,
    n_splits: int = 5,
    min_test_per_class: int = 5,
    gap_trials: int = 5,
    seed: int = 7,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create class-balanced contiguous test windows with a temporal training gap.

    Unequal overall class counts are balanced by a seeded, per-class sample.
    Window boundaries are then chosen only where cumulative class counts are
    equal, so every test window has the same number of examples per class.
    Training candidates exclude the complete test window and neighboring
    ``gap_trials`` in recording order, then are downsampled to equal class
    counts. The returned indices always refer to the original trial order.
    """
    label_array = np.asarray(labels)
    if label_array.ndim != 1 or label_array.size == 0:
        raise ValueError("Labels must be a non-empty one-dimensional sequence")
    if n_splits < 2:
        raise ValueError("At least two contiguous folds are required")
    if min_test_per_class < 1 or gap_trials < 0:
        raise ValueError("Minimum test trials must be positive and gap non-negative")

    classes, counts = np.unique(label_array, return_counts=True)
    if classes.size < 2:
        raise ValueError("At least two classes are required")
    balanced_count = int(counts.min())
    if balanced_count < min_test_per_class * 2:
        raise ValueError(
            "Each class needs at least twice min_test_per_class trials "
            "to create balanced train and test data"
        )

    rng = np.random.default_rng(seed)
    retained: list[int] = []
    for class_name in classes:
        class_indices = np.flatnonzero(label_array == class_name)
        if class_indices.size > balanced_count:
            class_indices = np.sort(
                rng.choice(class_indices, size=balanced_count, replace=False)
            )
        retained.extend(class_indices.tolist())
    retained_indices = np.asarray(sorted(retained), dtype=int)

    # Prefix positions with equal class counts are the only valid boundaries
    # for class-balanced contiguous windows.
    class_to_index = {class_name: index for index, class_name in enumerate(classes)}
    cumulative = np.zeros(classes.size, dtype=int)
    boundaries: list[tuple[int, int]] = [(0, 0)]
    for position, trial_index in enumerate(retained_indices, start=1):
        cumulative[class_to_index[label_array[trial_index]]] += 1
        if np.all(cumulative == cumulative[0]):
            boundaries.append((position, int(cumulative[0])))

    target_folds = min(n_splits, balanced_count // min_test_per_class)
    partition: tuple[int, ...] | None = None
    for fold_count in range(target_folds, 1, -1):
        target_count = balanced_count / fold_count

        @lru_cache(maxsize=None)
        def best_suffix(start_boundary: int, folds_left: int):
            """Find a balanced partition nearest the target fold size."""
            start_position, start_count = boundaries[start_boundary]
            if folds_left == 0:
                if start_position == len(retained_indices):
                    return 0.0, ()
                return None

            best = None
            remaining_minimum = (folds_left - 1) * min_test_per_class
            for end_boundary in range(start_boundary + 1, len(boundaries)):
                end_position, end_count = boundaries[end_boundary]
                per_class = end_count - start_count
                if per_class < min_test_per_class:
                    continue
                if balanced_count - end_count < remaining_minimum:
                    continue
                suffix = best_suffix(end_boundary, folds_left - 1)
                if suffix is None:
                    continue
                score = (per_class - target_count) ** 2 + suffix[0]
                candidate = (score, (end_boundary,) + suffix[1])
                if best is None or candidate[0] < best[0]:
                    best = candidate
            return best

        result = best_suffix(0, fold_count)
        if result is not None:
            partition = result[1]
            break

    if partition is None:
        raise ValueError(
            "Could not form at least two contiguous class-balanced windows "
            "with the requested minimum trials per class"
        )

    fold_boundaries = [0, *partition]
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_index, (start_boundary, end_boundary) in enumerate(
        zip(fold_boundaries[:-1], fold_boundaries[1:])
    ):
        start_position, _ = boundaries[start_boundary]
        end_position, _ = boundaries[end_boundary]
        test_indices = retained_indices[start_position:end_position]
        window_start = int(test_indices[0])
        window_end = int(test_indices[-1])
        gap_start = max(0, window_start - gap_trials)
        gap_end = min(label_array.size, window_end + gap_trials + 1)
        train_candidates = retained_indices[
            (retained_indices < gap_start) | (retained_indices >= gap_end)
        ]

        train_by_class = [
            train_candidates[label_array[train_candidates] == class_name]
            for class_name in classes
        ]
        train_count = min((indices.size for indices in train_by_class), default=0)
        if train_count == 0:
            raise ValueError(
                f"Fold {fold_index} has no balanced training examples after applying "
                f"the {gap_trials}-trial gap"
            )
        fold_rng = np.random.default_rng(seed + fold_index + 1)
        train_indices = np.sort(
            np.concatenate(
                [
                    fold_rng.choice(indices, size=train_count, replace=False)
                    if indices.size > train_count
                    else indices
                    for indices in train_by_class
                ]
            )
        )
        splits.append((train_indices, np.sort(test_indices)))
    return splits


def nested_contiguous_splits(
    labels: Sequence[str],
    *,
    outer_n_splits: int = 5,
    outer_min_test_per_class: int = 5,
    inner_n_splits: int = 5,
    inner_min_test_per_class: int = 2,
    gap_trials: int = 5,
    seed: int = 7,
) -> list[tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]]:
    """Build nested balanced time-block folds and reject discontinuous inner tests."""
    label_array = np.asarray(labels)
    outer_splits = balanced_contiguous_splits(
        label_array,
        n_splits=outer_n_splits,
        min_test_per_class=outer_min_test_per_class,
        gap_trials=gap_trials,
        seed=seed,
    )
    nested_splits: list[
        tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]
    ] = []
    for outer_index, (outer_train, outer_test) in enumerate(outer_splits):
        local_splits = balanced_contiguous_splits(
            label_array[outer_train],
            n_splits=inner_n_splits,
            min_test_per_class=inner_min_test_per_class,
            gap_trials=gap_trials,
            seed=seed + 1000 + outer_index,
        )
        inner_splits = [
            (outer_train[inner_train], outer_train[inner_test])
            for inner_train, inner_test in local_splits
            if inner_test.size > 0
            and np.all(np.diff(outer_train[inner_test]) == 1)
        ]
        if len(inner_splits) < 2:
            raise ValueError(
                f"Outer fold {outer_index} has fewer than two valid contiguous "
                "inner folds after preserving original trial order"
            )
        nested_splits.append((outer_train, outer_test, inner_splits))
    return nested_splits


def grouped_accuracy(
    estimator: object,
    features: np.ndarray,
    labels: np.ndarray,
    groups: Sequence[str],
) -> tuple[float, list[FoldReport]]:
    """Run leave-one-group-out without fitting preprocessing on the test group."""
    if features.shape[0] != labels.shape[0] or len(labels) != len(groups):
        raise ValueError("Features, labels, and groups must have the same trial count")
    reports: list[FoldReport] = []
    accuracies: list[float] = []
    splitter = LeaveOneGroupOut()
    for train, test in splitter.split(features, labels, np.asarray(groups)):
        model = clone(estimator)
        model.fit(features[train], labels[train])
        predicted = model.predict(features[test])
        reports.append(FoldReport(str(np.asarray(groups)[test].tolist()), labels[test], predicted))
        accuracies.append(float(np.mean(predicted == labels[test])))
    if not accuracies:
        raise ValueError("No group folds could be constructed")
    return float(np.mean(accuracies)), reports
