"""Reproduce the legacy evaluation null and audit local ds004306 metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .features import band_power
from .primary_dataset_demo import (
    _find_files,
    _group_predictions,
    _parse_trial_name,
    load_pictorial_epochs,
)


def _clean_event_name(value: object) -> str:
    """Remove the BIDS row prefix and stream suffix from an event name."""
    name = re.sub(r"^[^,]*,\s*", "", str(value))
    return re.sub(r"###.*$", "", name)


def _sample_onset_alignment(
    events: pd.DataFrame,
    event_path: Path,
) -> dict[str, object]:
    """Check BIDS event samples against onsets and the recording sample rate."""
    if "sample" not in events.columns:
        return {"status": "unavailable", "reason": "events.tsv has no sample column"}

    eeg_json_paths = sorted(event_path.parent.glob("*_eeg.json"))
    if not eeg_json_paths:
        return {
            "status": "unavailable",
            "reason": "No matching EEG sidecar provides SamplingFrequency",
        }
    with eeg_json_paths[0].open(encoding="utf-8") as stream:
        eeg_metadata = json.load(stream)
    sampling_frequency = eeg_metadata.get("SamplingFrequency")
    if sampling_frequency is None:
        return {
            "status": "unavailable",
            "reason": f"{eeg_json_paths[0].name} has no SamplingFrequency",
        }

    samples = pd.to_numeric(events["sample"], errors="coerce").to_numpy(dtype=float)
    onsets = pd.to_numeric(events["onset"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(samples) & np.isfinite(onsets)
    if not np.any(valid):
        return {"status": "unavailable", "reason": "No finite sample/onset pairs"}
    differences = samples[valid] - onsets[valid] * float(sampling_frequency)
    return {
        "status": "checked",
        "sampling_frequency_hz": float(sampling_frequency),
        "event_rows_checked": int(np.count_nonzero(valid)),
        "exact_match_rows": int(np.count_nonzero(np.abs(differences) <= 1e-6)),
        "max_absolute_difference_samples": float(np.max(np.abs(differences))),
    }


def _event_inventory(dataset_root: Path) -> dict[str, object]:
    """Summarize locally present event tables, timing, and EEG file pairs."""
    sessions: list[dict[str, object]] = []
    for event_path in sorted(Path(dataset_root).glob("sub-*/ses-*/eeg/*_events.tsv")):
        events = pd.read_csv(event_path, sep="\t").sort_values("onset")
        parsed = [
            _parse_trial_name(value)
            for value in events["trial_type"].astype(str)
        ]
        task_events = [
            {
                "onset": float(row.onset),
                "task": parsed_value[0],
                "class": parsed_value[1],
                "complexity": parsed_value[2],
            }
            for row, parsed_value in zip(events.itertuples(index=False), parsed)
            if parsed_value is not None
        ]
        counts: dict[str, int] = {}
        for item in task_events:
            key = f"{item['task']}:{item['class']}:{item['complexity']}"
            counts[key] = counts.get(key, 0) + 1

        imagery = [item for item in task_events if item["task"] == "imagination"]
        block_sizes: list[int] = []
        if imagery:
            current_size = 1
            for previous, current in zip(imagery[:-1], imagery[1:]):
                if float(current["onset"]) - float(previous["onset"]) > 20.0:
                    block_sizes.append(current_size)
                    current_size = 1
                else:
                    current_size += 1
            block_sizes.append(current_size)

        paired_gaps: list[float] = []
        used_imagination: set[int] = set()
        for perception in (item for item in task_events if item["task"] == "perception"):
            candidates = [
                (
                    float(item["onset"]) - float(perception["onset"]),
                    index,
                    item,
                )
                for index, item in enumerate(task_events)
                if index not in used_imagination
                and item["task"] == "imagination"
                and item["class"] == perception["class"]
                and item["complexity"] == perception["complexity"]
                and 0.0 < float(item["onset"]) - float(perception["onset"]) <= 5.0
            ]
            if candidates:
                onset_gap, index, imagination = min(candidates)
                used_imagination.add(index)
                paired_gaps.append(onset_gap)

        session_root = event_path.parents[1]
        raw_sets = sorted(session_root.glob("eeg/*.set"))
        missing_fdt = [
            str(path.relative_to(dataset_root))
            for path in raw_sets
            if not path.with_suffix(".fdt").exists()
        ]
        participant_directory = event_path.parents[2].name
        session_directory = event_path.parents[1].name
        derivative_dir = (
            Path(dataset_root)
            / "derivatives"
            / "preprocessed"
            / participant_directory
            / session_directory
            / "eeg"
        )
        fif_files = sorted(derivative_dir.glob("*.fif"))
        sessions.append(
            {
                "participant_directory": participant_directory,
                "session": session_directory,
                "event_file": str(event_path.relative_to(dataset_root)),
                "event_columns": list(events.columns),
                "sample_onset_alignment": _sample_onset_alignment(
                    events,
                    event_path,
                ),
                "pictorial_trial_counts_by_task_class_complexity": counts,
                "pictorial_perception_imagination_pairs": len(paired_gaps),
                "paired_onset_gap_seconds": (
                    {
                        "min": float(np.min(paired_gaps)),
                        "median": float(np.median(paired_gaps)),
                        "max": float(np.max(paired_gaps)),
                    }
                    if paired_gaps
                    else None
                ),
                "imagination_recording_block_sizes_using_20s_gap": block_sizes,
                "raw_set_files_missing_fdt": missing_fdt,
                "preprocessed_fif_files": [
                    {
                        "path": str(path.relative_to(dataset_root)),
                        "bytes": path.stat().st_size,
                    }
                    for path in fif_files
                ],
                "first_pictorial_events": task_events[:12],
            }
        )

    participants_path = Path(dataset_root) / "participants.tsv"
    participant_ids: list[str] = []
    if participants_path.is_file():
        participant_ids = (
            pd.read_csv(participants_path, sep="\t")["participant_id"]
            .astype(str)
            .tolist()
        )
    return {
        "participants_tsv_count": len(participant_ids),
        "participants_tsv_ids": participant_ids,
        "dataset_readme_claim": "13 participants",
        "Wilson_2023_paper_claim": "12 participants; 9 with one session and 3 with two (15 sessions)",
        "participant_count_discrepancy": (
            "Unresolved: local participants.tsv has "
            f"{len(participant_ids)} rows; dataset README says 13; Wilson et al. says 12."
        ),
        "locally_available_event_sessions": sessions,
        "picture_id_status": (
            "No unique picture ID column is present in the local events.tsv files; "
            "event labels provide task, category, and complexity."
        ),
    }


def _legacy_null_summary(
    dataset_root: Path,
    permutations: int,
    seed: int,
) -> dict[str, object]:
    """Reproduce the old class-by-complexity GroupKFold and its shuffled-label null."""
    events_path, fif_path, _ = _find_files(dataset_root, "sub-03", "ses-03")
    epochs, metadata = load_pictorial_epochs(events_path, fif_path, "imagination")
    features, _ = band_power(epochs.get_data(copy=True), epochs.info["sfreq"])
    labels = metadata["label"].to_numpy(dtype=str)
    groups = metadata["group"].to_numpy(dtype=str)
    observed_predictions = _group_predictions(features, labels, groups, seed)
    observed_accuracy = float(accuracy_score(labels, observed_predictions))
    observed_balanced_accuracy = float(
        balanced_accuracy_score(labels, observed_predictions)
    )

    fold_test_class_counts: list[dict[str, object]] = []
    splitter = GroupKFold(n_splits=len(np.unique(groups)))
    for _, test_indices in splitter.split(features, labels, groups):
        fold_test_class_counts.append(
            {
                "group": str(np.unique(groups[test_indices])[0]),
                "class_counts": {
                    str(class_name): int(count)
                    for class_name, count in zip(
                        *np.unique(labels[test_indices], return_counts=True)
                    )
                },
            }
        )

    rng = np.random.default_rng(seed)
    null_accuracy: list[float] = []
    null_balanced_accuracy: list[float] = []
    for _ in range(permutations):
        shuffled = rng.permutation(labels)
        predicted = _group_predictions(features, shuffled, groups, seed)
        null_accuracy.append(float(accuracy_score(shuffled, predicted)))
        null_balanced_accuracy.append(
            float(balanced_accuracy_score(shuffled, predicted))
        )
    return {
        "task": "pictorial imagination",
        "participant": "sub-03",
        "session": "ses-03",
        "input_trials_per_class": {
            str(class_name): int(count)
            for class_name, count in zip(*np.unique(labels, return_counts=True))
        },
        "legacy_split": "leave one class-by-complexity group out (9 GroupKFold folds)",
        "legacy_observed_accuracy": observed_accuracy,
        "legacy_observed_balanced_accuracy": observed_balanced_accuracy,
        "chance_level": 1.0 / len(np.unique(labels)),
        "fold_test_class_counts": fold_test_class_counts,
        "permutation_count": permutations,
        "shuffled_label_null_mean_accuracy": float(np.mean(null_accuracy)),
        "shuffled_label_null_sd_accuracy": float(np.std(null_accuracy, ddof=1)),
        "shuffled_label_null_5th_95th_percentiles_accuracy": [
            float(value) for value in np.quantile(null_accuracy, [0.05, 0.95])
        ],
        "shuffled_label_null_mean_balanced_accuracy": float(
            np.mean(null_balanced_accuracy)
        ),
        "interpretation": (
            "The shuffled-label mean is near 3-class chance, so this diagnostic "
            "does not support a clearly below-chance null caused by this split. "
            "However, every legacy test fold contains only one true class, so the "
            "split violates the class-balanced-fold analysis rule."
        ),
    }


def run_stage0_diagnostics(
    dataset_root: Path,
    *,
    permutations: int = 199,
    seed: int = 7,
) -> dict[str, object]:
    """Run the Stage 0 data inventory and legacy evaluation diagnostic."""
    if permutations < 2:
        raise ValueError("At least two permutations are required to estimate null spread")
    dataset_root = Path(dataset_root)
    return {
        "diagnostic": "Stage 0 dataset and legacy split audit",
        "seed": seed,
        "dataset_inventory": _event_inventory(dataset_root),
        "legacy_evaluation_null": _legacy_null_summary(
            dataset_root,
            permutations,
            seed,
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stage 0 diagnostics, save a JSON report, and print it."""
    parser = argparse.ArgumentParser(
        description="Audit ds004306 event metadata and reproduce the legacy CV null."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/ds004306"))
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/stage0_diagnostic.json"))
    args = parser.parse_args(argv)
    report = run_stage0_diagnostics(
        args.dataset_root,
        permutations=args.permutations,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
