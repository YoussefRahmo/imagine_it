"""Train and demonstrate a held-out EEG-to-class-to-image prediction."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Sequence

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import balanced_contiguous_splits
from .features import band_power
from .image_lookup import lookup_image


DEFAULT_GAP_TRIALS = 5


@dataclass(frozen=True)
class DemoResult:
    """Store out-of-fold predictions, summary metrics, and one EEG trial."""

    task: str
    participant: str
    y_true: np.ndarray
    y_pred: np.ndarray
    groups: np.ndarray
    trial_metadata: pd.DataFrame
    eeg_data: np.ndarray
    channel_names: tuple[str, ...]
    sampling_rate: float
    accuracy: float
    balanced_accuracy: float
    permutation_p_value: float
    permutation_count: int
    permutation_null_mean: float = float("nan")
    fold_count: int = 0
    gap_trials: int = 0
    epoch_seconds: float = 4.0
    total_trial_count: int = 0
    trial_counts: dict[str, int] = field(default_factory=dict)


def _parse_trial_name(value: object) -> tuple[str, str, str] | None:
    """Parse a cleaned pictorial perception or imagination event label."""
    name = re.sub(r"^[^,]*,\s*", "", str(value))
    name = re.sub(r"###.*$", "", name)
    match = re.fullmatch(
        r"(Perception|Imagination)_image_(penguin|guitar|flower)_([A-Za-z]+)",
        name,
    )
    if match is None:
        return None
    return match.group(1).lower(), match.group(2).lower(), match.group(3).lower()


def _event_onset(row: dict[str, object]) -> float:
    """Return an event onset for chronological sorting."""
    return float(row["onset"])


def _find_files(
    dataset_root: Path,
    participant: str,
    session: str,
) -> tuple[Path, Path, Path]:
    """Find events, preprocessed FIF, and representative stimulus folder."""
    eeg_dir = dataset_root / participant / session / "eeg"
    event_files = sorted(eeg_dir.glob("*_events.tsv"))
    derivative_dir = (
        dataset_root / "derivatives" / "preprocessed" / participant / session / "eeg"
    )
    fif_files = sorted(
        path
        for path in derivative_dir.glob("*_50_ica_eeg.fif")
        if not re.search(r"_eeg-\d+\.fif$", path.name)
    )
    stimulus_dir = dataset_root / "stimuli" / "pictorial" / "highres"
    if not event_files:
        raise FileNotFoundError(f"No BIDS events.tsv file found under {eeg_dir}")
    if not fif_files:
        raise FileNotFoundError(
            f"No preprocessed *_50_ica_eeg.fif found under {derivative_dir}. "
            "Download the dataset's preprocessed derivatives first."
        )
    if not stimulus_dir.is_dir():
        raise FileNotFoundError(f"Dataset pictorial stimuli folder not found: {stimulus_dir}")
    return event_files[0], fif_files[0], stimulus_dir


def load_pictorial_epochs(
    events_path: Path,
    fif_path: Path,
    task: str,
    window_seconds: float | None = None,
    target_rate: float = 256.0,
) -> tuple[mne.Epochs, pd.DataFrame]:
    """Load MNE epochs for one pictorial task and align labels from BIDS events."""
    if task not in {"imagination", "perception"}:
        raise ValueError("Task must be 'imagination' or 'perception'")
    if window_seconds is None:
        window_seconds = 4.0 if task == "imagination" else 3.0
    if window_seconds <= 0 or target_rate <= 0:
        raise ValueError("Window duration and target sampling rate must be positive")

    event_table = pd.read_csv(events_path, sep="\t")
    required = {"onset", "trial_type"}
    missing = required.difference(event_table.columns)
    if missing:
        raise ValueError(f"Events file is missing columns: {', '.join(sorted(missing))}")

    selected: list[dict[str, object]] = []
    for row in event_table.itertuples(index=False):
        parsed = _parse_trial_name(getattr(row, "trial_type"))
        if parsed is None or parsed[0] != task:
            continue
        selected.append(
            {
                "onset": float(getattr(row, "onset")),
                "task": parsed[0],
                "label": parsed[1],
                "complexity": parsed[2],
            }
        )
    if not selected:
        raise ValueError(f"No pictorial {task} events found in {events_path}")
    selected.sort(key=_event_onset)

    raw = mne.io.read_raw_fif(fif_path, preload=False, verbose="ERROR")
    event_names = sorted(
        {f"{row['label']}:{row['complexity']}" for row in selected}
    )
    event_id = {name: index + 1 for index, name in enumerate(event_names)}
    rows_by_sample: dict[int, dict[str, object]] = {}
    event_rows: list[list[int]] = []
    for row in selected:
        sample = int(raw.time_as_index(row["onset"], use_rounding=True)[0] + raw.first_samp)
        group_name = f"{row['label']}:{row['complexity']}"
        event_rows.append([sample, 0, event_id[group_name]])
        rows_by_sample[sample] = {
            **row,
            "group": group_name,
            "picture_id": None,
        }

    events = np.asarray(event_rows, dtype=np.int64)
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=0.0,
        tmax=window_seconds - (1.0 / raw.info["sfreq"]),
        baseline=None,
        picks="eeg",
        preload=True,
        reject_by_annotation=False,
        event_repeated="error",
        verbose="ERROR",
    )
    metadata = pd.DataFrame(
        [rows_by_sample[int(sample)] for sample in epochs.events[:, 0]]
    )
    epochs.resample(target_rate, verbose="ERROR")
    return epochs, metadata.reset_index(drop=True)


def _make_classifier(seed: int) -> object:
    """Build a regularized linear classifier with fold-local feature scaling."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        ),
    )


def _group_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Create one out-of-fold prediction per trial with entire groups held out."""
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("At least three independent groups are needed for grouped CV")
    predictions = np.empty(labels.shape, dtype=labels.dtype)
    splitter = GroupKFold(n_splits=len(unique_groups))
    for train_indices, test_indices in splitter.split(features, labels, groups):
        model = _make_classifier(seed)
        model.fit(features[train_indices], labels[train_indices])
        predictions[test_indices] = model.predict(features[test_indices])
    return predictions


def _balanced_block_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one model per fold and return sorted held-out trial indices/predictions."""
    predictions = np.empty(labels.shape, dtype=labels.dtype)
    evaluated = np.zeros(labels.shape, dtype=bool)
    for train_indices, test_indices in splits:
        model = _make_classifier(seed)
        model.fit(features[train_indices], labels[train_indices])
        predictions[test_indices] = model.predict(features[test_indices])
        evaluated[test_indices] = True
    evaluated_indices = np.flatnonzero(evaluated)
    return evaluated_indices, predictions[evaluated_indices]


def _balanced_block_permutation_test(
    features: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    observed_balanced_accuracy: float,
    permutations: int,
    seed: int,
) -> tuple[float, float]:
    """Shuffle labels within fixed balanced time blocks and return p-value/null mean."""
    if permutations <= 0:
        raise ValueError("Permutation count must be positive")
    evaluated_indices = np.sort(np.concatenate([test for _, test in splits]))
    rng = np.random.default_rng(seed)
    null_scores: list[float] = []
    extreme = 0
    for _ in range(permutations):
        shuffled_labels = labels.copy()
        for _, test_indices in splits:
            shuffled_labels[test_indices] = rng.permutation(labels[test_indices])
        _, predicted = _balanced_block_predictions(
            features,
            shuffled_labels,
            splits,
            seed,
        )
        score = float(
            balanced_accuracy_score(
                shuffled_labels[evaluated_indices],
                predicted,
            )
        )
        null_scores.append(score)
        if score >= observed_balanced_accuracy:
            extreme += 1
    return (
        (extreme + 1.0) / (permutations + 1.0),
        float(np.mean(null_scores)),
    )


def _group_permutation_test(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    observed_balanced_accuracy: float,
    permutations: int,
    seed: int,
) -> float:
    """Estimate chance significance by shuffling class assignments across groups."""
    if permutations <= 0:
        return float("nan")
    group_labels: dict[str, str] = {}
    for group in np.unique(groups):
        values = np.unique(labels[groups == group])
        if len(values) != 1:
            raise ValueError(f"CV group {group!r} contains multiple class labels")
        group_labels[str(group)] = str(values[0])
    group_names = np.asarray(list(group_labels))
    strata: dict[str, list[str]] = {}
    for group in group_names:
        complexity = str(group).rsplit(":", 1)[-1]
        strata.setdefault(complexity, []).append(str(group))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(permutations):
        mapping: dict[str, str] = {}
        for stratum_groups in strata.values():
            labels_in_stratum = [group_labels[group] for group in stratum_groups]
            mapping.update(
                zip(
                    stratum_groups,
                    rng.permutation(labels_in_stratum).tolist(),
                )
            )
        shuffled_labels = np.asarray([mapping[str(group)] for group in groups])
        predicted = _group_predictions(features, shuffled_labels, groups, seed)
        if (
            balanced_accuracy_score(shuffled_labels, predicted)
            >= observed_balanced_accuracy
        ):
            extreme += 1
    return (extreme + 1.0) / (permutations + 1.0)


def run_demo(
    dataset_root: Path,
    participant: str = "sub-03",
    session: str = "ses-03",
    task: str = "imagination",
    permutations: int = 199,
    seed: int = 7,
) -> tuple[DemoResult, dict[str, Path], float, float]:
    """Run balanced contiguous-block EEG classification and return its report."""
    if permutations < 1:
        raise ValueError("At least one group permutation is required")
    dataset_root = Path(dataset_root)
    event_path, fif_path, stimulus_dir = _find_files(
        dataset_root, participant, session
    )
    epochs, metadata = load_pictorial_epochs(event_path, fif_path, task)
    signal = epochs.get_data(copy=True)
    features, _ = band_power(signal, epochs.info["sfreq"])
    labels = metadata["label"].to_numpy(dtype=str)
    splits = balanced_contiguous_splits(
        labels,
        n_splits=5,
        min_test_per_class=5,
        gap_trials=DEFAULT_GAP_TRIALS,
        seed=seed,
    )
    evaluated_indices, predictions = _balanced_block_predictions(
        features,
        labels,
        splits,
        seed,
    )
    evaluated_labels = labels[evaluated_indices]
    accuracy = float(accuracy_score(evaluated_labels, predictions))
    balanced_accuracy = float(
        balanced_accuracy_score(evaluated_labels, predictions)
    )
    permutation_p, permutation_null_mean = _balanced_block_permutation_test(
        features,
        labels,
        splits,
        balanced_accuracy,
        permutations,
        seed,
    )
    image_manifest: dict[str, Path] = {}
    for class_name in sorted(np.unique(labels)):
        candidates = sorted(
            path
            for path in stimulus_dir.glob(f"{class_name}/*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not candidates:
            raise FileNotFoundError(
                f"No high-resolution stimulus image found for {class_name}"
            )
        image_manifest[class_name] = candidates[0]

    result = DemoResult(
        task=task,
        participant=participant,
        y_true=evaluated_labels,
        y_pred=predictions,
        groups=metadata["group"].to_numpy(dtype=str)[evaluated_indices],
        trial_metadata=metadata.iloc[evaluated_indices].reset_index(drop=True),
        eeg_data=signal[evaluated_indices],
        channel_names=tuple(epochs.ch_names),
        sampling_rate=float(epochs.info["sfreq"]),
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        permutation_p_value=permutation_p,
        permutation_count=permutations,
        permutation_null_mean=permutation_null_mean,
        fold_count=len(splits),
        gap_trials=DEFAULT_GAP_TRIALS,
        epoch_seconds=float(epochs.times[-1] + (1.0 / epochs.info["sfreq"])),
        total_trial_count=len(labels),
        trial_counts={
            str(class_name): int(count)
            for class_name, count in metadata["label"].value_counts().items()
        },
    )
    return result, image_manifest, accuracy, balanced_accuracy


def save_demo_figure(
    result: DemoResult,
    image_manifest: dict[str, Path],
    output_path: Path,
    example_index: int = 0,
) -> None:
    """Plot one held-out EEG epoch beside its predicted class stimulus image."""
    if not 0 <= example_index < len(result.y_true):
        raise IndexError("Example index is outside the available trial range")
    predicted_class = str(result.y_pred[example_index])
    true_class = str(result.y_true[example_index])
    image_path = lookup_image(predicted_class, image_manifest)
    image = plt.imread(image_path)

    preferred = ("O1", "O2", "Oz", "POz", "P3", "P4", "Pz", "CPz")
    signal_names = [name for name in preferred if name in result.channel_names]
    if not signal_names:
        signal_names = list(result.channel_names[: min(6, len(result.channel_names))])
    signal_indices = [result.channel_names.index(name) for name in signal_names]
    samples = result.eeg_data[example_index, signal_indices] * 1e6
    time_axis = np.arange(samples.shape[1]) / result.sampling_rate
    channel_spans = np.ptp(samples, axis=1)
    spacing = float(np.max(channel_spans) * 1.5)
    if not np.isfinite(spacing) or spacing <= 0:
        spacing = 1.0
    offsets = np.arange(len(signal_names), dtype=float) * spacing

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        gridspec_kw={"width_ratios": [1.5, 1.0]},
        constrained_layout=True,
    )
    for channel_index, channel_name in enumerate(signal_names):
        trace = samples[channel_index] + offsets[channel_index]
        axes[0].plot(time_axis, trace, linewidth=0.7)
    axes[0].set(
        title=f"Actual {result.task} EEG (held-out trial)",
        xlabel="Seconds from event onset",
        ylabel="EEG amplitude (uV; vertically offset)",
    )
    axes[0].set_yticks(offsets)
    axes[0].set_yticklabels(signal_names)
    axes[1].imshow(image)
    axes[1].axis("off")
    axes[1].set_title(f"Image lookup for predicted class: {predicted_class}")
    status = "correct" if predicted_class == true_class else "incorrect"
    chance = 1.0 / len(np.unique(result.y_true))
    figure.suptitle(
        f"{result.participant} {result.task} | true: {true_class} | "
        f"predicted: {predicted_class} ({status})\n"
        f"Contiguous-block CV: accuracy {result.accuracy:.1%}, balanced accuracy "
        f"{result.balanced_accuracy:.1%}, chance {chance:.1%}, "
        f"block-permutation p={result.permutation_p_value:.3f}\n"
        f"{result.fold_count} balanced folds; {result.gap_trials}-trial gap; "
        f"permutation-null mean={result.permutation_null_mean:.1%}\n"
        f"Held-out example; class-level image lookup only "
        f"(representative stimulus: {image_path.name})",
        fontsize=10,
    )
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for the primary dataset demonstration."""
    parser = argparse.ArgumentParser(
        description="Classify real ds004306 EEG and look up a stored class image."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/ds004306"))
    parser.add_argument("--participant", default="sub-03")
    parser.add_argument("--session", default="ses-03")
    parser.add_argument(
        "--task",
        choices=("imagination", "perception"),
        default="imagination",
    )
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/primary_dataset_demo.png"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the primary EEG-to-class-to-image demo and print evaluation details."""
    args = _build_parser().parse_args(argv)
    result, images, accuracy, balanced_accuracy = run_demo(
        args.dataset_root,
        participant=args.participant,
        session=args.session,
        task=args.task,
        permutations=args.permutations,
        seed=args.seed,
    )
    save_demo_figure(
        result,
        images,
        args.output,
        example_index=args.example_index,
    )
    class_counts = pd.Series(result.y_true).value_counts().sort_index().to_dict()
    class_accuracy = {
        class_name: float(
            np.mean(result.y_pred[result.y_true == class_name] == class_name)
        )
        for class_name in sorted(np.unique(result.y_true))
    }
    group_accuracy = {
        group: float(
            np.mean(result.y_pred[result.groups == group] == result.y_true[result.groups == group])
        )
        for group in sorted(np.unique(result.groups))
    }
    print(
        json.dumps(
            {
                "task": result.task,
                "participant": result.participant,
                "channels": len(result.channel_names),
                "sampling_rate_hz": result.sampling_rate,
                "trials_per_class": result.trial_counts,
                "evaluated_trials": len(result.y_true),
                "evaluated_trials_per_class": class_counts,
                "total_trials": result.total_trial_count,
                "excluded_from_balanced_evaluation": (
                    result.total_trial_count - len(result.y_true)
                ),
                "chance_level": 1.0 / len(class_counts),
                "split": "contiguous class-balanced trial blocks with temporal gap",
                "fold_count": result.fold_count,
                "gap_trials": result.gap_trials,
                "epoch_seconds": result.epoch_seconds,
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
                "per_class_accuracy": class_accuracy,
                "per_class_complexity_group_accuracy": group_accuracy,
                "group_permutation_count": result.permutation_count,
                "group_permutation_p_value": result.permutation_p_value,
                "permutation_null_mean_balanced_accuracy": result.permutation_null_mean,
                "permutation_test_metric": "balanced_accuracy",
                "example_index": args.example_index,
                "example_true_class": str(result.y_true[args.example_index]),
                "example_predicted_class": str(result.y_pred[args.example_index]),
                "representative_class_images": {
                    label: str(path) for label, path in images.items()
                },
                "figure": str(args.output),
                "warning": (
                    "Single participant/session exploratory demo. Unique picture "
                    "IDs are missing; this is not picture-held-out or cross-participant validation."
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
