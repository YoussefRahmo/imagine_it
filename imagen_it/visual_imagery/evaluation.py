"""Leakage-aware synthetic and dataset evaluation utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut


@dataclass(frozen=True)
class FoldReport:
    """Hold the predictions and ground truth for one group-held-out fold."""

    fold_name: str
    y_true: np.ndarray
    y_pred: np.ndarray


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
