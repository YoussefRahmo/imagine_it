"""Paired perception-versus-imagination positive control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from .features import band_power
from .primary_dataset_demo import _find_files, load_pictorial_epochs


def contiguous_pair_splits(
    pair_count: int,
    *,
    n_splits: int = 5,
    gap_pairs: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create contiguous held-out pair blocks with neighboring pairs gapped."""
    if pair_count < n_splits * 2 or n_splits < 2 or gap_pairs < 0:
        raise ValueError("Need at least two sufficiently large folds and a non-negative gap")
    chunks = np.array_split(np.arange(pair_count, dtype=int), n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for chunk in chunks:
        start = int(chunk[0])
        end = int(chunk[-1]) + 1
        train_pairs = np.concatenate(
            (
                np.arange(max(0, start - gap_pairs), dtype=int),
                np.arange(min(pair_count, end + gap_pairs), pair_count, dtype=int),
            )
        )
        if train_pairs.size == 0:
            raise ValueError("The temporal gap leaves a fold with no training pairs")
        train_indices = np.sort(np.column_stack((2 * train_pairs, 2 * train_pairs + 1)).ravel())
        test_indices = np.sort(np.column_stack((2 * chunk, 2 * chunk + 1)).ravel())
        splits.append((train_indices, test_indices))
    return splits


def _predict(
    features: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit fold-local scaled logistic regression and return held-out predictions."""
    predictions = np.empty(labels.shape, dtype=labels.dtype)
    tested = np.zeros(labels.shape, dtype=bool)
    for train_indices, test_indices in splits:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
        model.fit(features[train_indices], labels[train_indices])
        predictions[test_indices] = model.predict(features[test_indices])
        tested[test_indices] = True
    indices = np.flatnonzero(tested)
    return indices, predictions[indices]


def _paired_permutation_test(
    features: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    observed: float,
    permutations: int,
    seed: int,
) -> tuple[float, float]:
    """Estimate task-label significance by swapping labels within each trial pair."""
    if permutations < 1:
        raise ValueError("At least one permutation is required")
    rng = np.random.default_rng(seed)
    tested = np.sort(np.concatenate([test for _, test in splits]))
    null_scores: list[float] = []
    exceedances = 0
    for _ in range(permutations):
        permuted = labels.copy()
        swap = rng.integers(0, 2, size=labels.size // 2, dtype=np.int8).astype(bool)
        for pair_index in np.flatnonzero(swap):
            first = 2 * pair_index
            permuted[first], permuted[first + 1] = (
                permuted[first + 1],
                permuted[first],
            )
        _, predictions = _predict(features, permuted, splits, seed)
        score = float(balanced_accuracy_score(permuted[tested], predictions))
        null_scores.append(score)
        if score >= observed:
            exceedances += 1
    return (
        (exceedances + 1.0) / (permutations + 1.0),
        float(np.mean(null_scores)),
    )


def run_task_control(
    dataset_root: Path,
    *,
    participant: str = "sub-03",
    session: str = "ses-03",
    permutations: int = 199,
    seed: int = 7,
) -> dict[str, object]:
    """Run a paired, contiguous-block perception-versus-imagination control."""
    if permutations < 1:
        raise ValueError("At least one permutation is required")
    events_path, fif_path, _ = _find_files(dataset_root, participant, session)
    perception, perception_metadata = load_pictorial_epochs(
        events_path,
        fif_path,
        "perception",
        window_seconds=3.0,
    )
    imagination, imagination_metadata = load_pictorial_epochs(
        events_path,
        fif_path,
        "imagination",
        window_seconds=3.0,
    )
    if len(perception_metadata) != len(imagination_metadata):
        raise ValueError(
            "Perception and imagination trial counts differ; ordered pairing is ambiguous"
        )
    keys = ["label", "complexity"]
    if not perception_metadata[keys].reset_index(drop=True).equals(
        imagination_metadata[keys].reset_index(drop=True)
    ):
        raise ValueError(
            "Perception and imagination event order does not support unambiguous pairing"
        )
    pair_gaps = (
        imagination_metadata["onset"].to_numpy(dtype=float)
        - perception_metadata["onset"].to_numpy(dtype=float)
    )
    if np.any(pair_gaps <= 3.0):
        raise ValueError(
            "Perception and imagination epochs overlap; cannot use paired control"
        )

    perception_features, _ = band_power(
        perception.get_data(copy=True),
        perception.info["sfreq"],
    )
    imagination_features, _ = band_power(
        imagination.get_data(copy=True),
        imagination.info["sfreq"],
    )
    features = np.empty(
        (2 * len(perception_metadata), perception_features.shape[1]),
        dtype=float,
    )
    features[0::2] = perception_features
    features[1::2] = imagination_features
    labels = np.tile(np.asarray(["perception", "imagination"]), len(perception_metadata))
    splits = contiguous_pair_splits(len(perception_metadata))
    test_indices, predictions = _predict(features, labels, splits, seed)
    accuracy = float(accuracy_score(labels[test_indices], predictions))
    balanced_accuracy = float(
        balanced_accuracy_score(labels[test_indices], predictions)
    )
    p_value, null_mean = _paired_permutation_test(
        features,
        labels,
        splits,
        balanced_accuracy,
        permutations,
        seed,
    )
    return {
        "participant": participant,
        "session": session,
        "task": "pictorial perception vs pictorial imagination",
        "epoch_seconds": 3.0,
        "trial_pairs": len(perception_metadata),
        "total_epochs": len(labels),
        "fold_count": len(splits),
        "gap_pairs": 5,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "chance_level": 0.5,
        "permutation_count": permutations,
        "permutation_p_value": p_value,
        "permutation_null_mean_balanced_accuracy": null_mean,
        "pairing": "ordered label+complexity match; no unique picture ID is available",
        "warning": (
            "This is task discrimination, not 3-class semantic decoding. "
            "It is a single-session control and does not establish new-person generalization."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run and print the paired task-control report as JSON."""
    parser = argparse.ArgumentParser(
        description="Run a paired perception-versus-imagination control on ds004306."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/ds004306"))
    parser.add_argument("--participant", default="sub-03")
    parser.add_argument("--session", default="ses-03")
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/task_control_sub-03_ses-03.json"),
    )
    args = parser.parse_args(argv)
    report = run_task_control(
        args.dataset_root,
        participant=args.participant,
        session=args.session,
        permutations=args.permutations,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
