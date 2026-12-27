"""Run the locked development-only time-domain perception analysis."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from operator import attrgetter
import gc
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Sequence

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import ttest_1samp
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .locking import ANALYSIS_PLAN_TAG, require_analysis_plan_lock
from .participants import canonical_participant_id
from .primary_dataset_demo import _parse_trial_name
from .task_control import contiguous_pair_splits
from .evaluation import (
    _time_block_splits,
    balanced_training_indices,
    nested_contiguous_splits,
)


CHANCE_LEVEL = 1.0 / 3.0
TARGET_RATE = 64.0
GAP_TRIALS = 5
PERMUTATION_COUNT = 199
WINDOWS = (
    ("slide_00", 0.0, 0.2),
    ("slide_01", 0.1, 0.3),
    ("slide_02", 0.2, 0.4),
    ("slide_03", 0.3, 0.5),
    ("slide_04", 0.4, 0.6),
    ("slide_05", 0.5, 0.7),
    ("slide_06", 0.6, 0.8),
    ("cumulative_04", 0.0, 0.4),
    ("cumulative_06", 0.0, 0.6),
    ("cumulative_08", 0.0, 0.8),
)
SLIDING_WINDOW_IDS = tuple(f"slide_{index:02d}" for index in range(7))
CLASS_NAMES = ("flower", "guitar", "penguin")


@dataclass(frozen=True)
class Candidate:
    """One predeclared time window, channel set, model, and regularization."""

    candidate_id: str
    window_id: str
    start_seconds: float
    end_seconds: float
    channel_set: str
    model_kind: str
    regularization: float | None


@dataclass(frozen=True)
class SessionCache:
    """Provenance-rich perception and imagination epochs for one session."""

    participant: str
    session: str
    perception_epochs: np.ndarray
    perception_labels: np.ndarray
    perception_complexity: np.ndarray
    perception_onsets: np.ndarray
    perception_times: np.ndarray
    imagination_epochs: np.ndarray
    imagination_labels: np.ndarray
    imagination_complexity: np.ndarray
    imagination_onsets: np.ndarray
    imagination_times: np.ndarray
    channel_names: tuple[str, ...]
    posterior_channels: tuple[str, ...]
    provenance: dict[str, object]


def _analysis_candidates() -> tuple[Candidate, ...]:
    """Create the exact, lexicographically ordered candidate search."""
    candidates: list[Candidate] = []
    for window_id, start, end in WINDOWS:
        for channel_set in ("all", "posterior"):
            for regularization in (0.01, 0.1, 1.0):
                candidates.append(
                    Candidate(
                        f"{window_id}|{channel_set}|logistic|C={regularization:g}",
                        window_id,
                        start,
                        end,
                        channel_set,
                        "logistic",
                        regularization,
                    )
                )
                candidates.append(
                    Candidate(
                        f"{window_id}|{channel_set}|riemann|C={regularization:g}",
                        window_id,
                        start,
                        end,
                        channel_set,
                        "riemann",
                        regularization,
                    )
                )
            candidates.append(
                Candidate(
                    f"{window_id}|{channel_set}|lda",
                    window_id,
                    start,
                    end,
                    channel_set,
                    "lda",
                    None,
                )
            )
    return tuple(sorted(candidates, key=attrgetter("candidate_id")))


def _is_fif_segment(path: Path) -> bool:
    """Identify a continuation segment rather than a base FIF file."""
    return re.search(r"_eeg-\d+\.fif$", path.name) is not None


def _is_event_task(value: object, task: str) -> bool:
    """Return whether an event label parses as the requested pictorial task."""
    parsed = _parse_trial_name(value)
    return parsed is not None and parsed[0] == task


def _candidate_rank(
    candidate_id: str,
    *,
    scores: dict[str, float],
) -> tuple[float, str]:
    """Rank candidates by descending inner score, then lexical ID."""
    return -scores[candidate_id], candidate_id


def _source_files(
    dataset_root: Path,
    participant: str,
    session: str,
) -> tuple[Path, Path, tuple[Path, ...]]:
    """Find the unique BIDS event table and base FIF with linked segments."""
    eeg_dir = dataset_root / participant / session / "eeg"
    event_files = sorted(eeg_dir.glob("*_events.tsv"))
    derivative_dir = (
        dataset_root / "derivatives" / "preprocessed" / participant / session / "eeg"
    )
    fif_files = tuple(
        sorted(
            derivative_dir.glob("*_50_ica_eeg*.fif"),
            key=_is_fif_segment,
        )
    )
    base_files = tuple(path for path in fif_files if not _is_fif_segment(path))
    if len(event_files) != 1:
        raise FileNotFoundError(
            f"Expected one BIDS events.tsv under {eeg_dir}, found {len(event_files)}"
        )
    if len(base_files) != 1 or not fif_files:
        raise FileNotFoundError(
            f"Expected one base preprocessed FIF and its linked segments under "
            f"{derivative_dir}, found {len(base_files)} base files and "
            f"{len(fif_files)} total FIF files"
        )
    for path in fif_files:
        if path.stat().st_size == 0:
            raise ValueError(f"Preprocessed FIF is empty: {path}")
    return event_files[0], base_files[0], fif_files


def _read_task_events(
    event_path: Path,
    task: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read and chronologically order pictorial events for one task."""
    events = pd.read_csv(event_path, sep="\t")
    missing = {"onset", "trial_type"}.difference(events.columns)
    if missing:
        raise ValueError(
            f"{event_path} is missing required columns: {', '.join(sorted(missing))}"
        )
    selected: list[dict[str, object]] = []
    for row in events.itertuples(index=False):
        parsed = _parse_trial_name(getattr(row, "trial_type"))
        if parsed is None or parsed[0] != task:
            continue
        selected.append(
            {
                "onset": float(getattr(row, "onset")),
                "task": task,
                "label": parsed[1],
                "complexity": parsed[2],
            }
        )
    if not selected:
        raise ValueError(f"No pictorial {task} events found in {event_path}")
    result = pd.DataFrame(selected).sort_values("onset", kind="stable").reset_index(drop=True)
    event_names = sorted(
        {f"{row.label}:{row.complexity}" for row in result.itertuples(index=False)}
    )
    event_id = {name: index + 1 for index, name in enumerate(event_names)}
    return result, event_id


def _posterior_channels(raw: mne.io.BaseRaw, eeg_channels: Sequence[str]) -> tuple[str, ...]:
    """Select the prespecified posterior channels from head-coordinate montage."""
    montage = raw.get_montage()
    if montage is None:
        raise ValueError("Preprocessed FIF has no montage; posterior set cannot be defined")
    positions = montage.get_positions()
    if positions.get("coord_frame") != "head":
        raise ValueError(
            "Preprocessed montage is not in head coordinates: "
            f"{positions.get('coord_frame')!r}"
        )
    channel_positions = positions["ch_pos"]
    posterior = tuple(
        sorted(
            name
            for name in eeg_channels
            if name not in {"M1", "M2"}
            and name in channel_positions
            and channel_positions[name][1] < -0.02
            and channel_positions[name][2] > 0.0
        )
    )
    if not posterior:
        raise ValueError("The locked posterior channel rule selected no EEG channels")
    return posterior


def _make_epochs(
    raw: mne.io.BaseRaw,
    events: pd.DataFrame,
    event_id: dict[str, int],
    task: str,
    picks: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Extract a complete task epoch and reject unexpected epoch loss."""
    start, end = (-0.5, 3.0) if task == "perception" else (0.0, 4.0)
    event_rows: list[list[int]] = []
    for row in events.itertuples(index=False):
        name = f"{row.label}:{row.complexity}"
        sample = int(raw.time_as_index(float(row.onset), use_rounding=True)[0] + raw.first_samp)
        event_rows.append([sample, 0, event_id[name]])
    mne_events = np.asarray(event_rows, dtype=np.int64)
    metadata = events[["onset", "label", "complexity", "task"]].copy()
    epochs = mne.Epochs(
        raw,
        mne_events,
        event_id=event_id,
        tmin=start,
        tmax=end,
        baseline=None,
        picks=picks,
        metadata=metadata,
        preload=True,
        reject_by_annotation=False,
        event_repeated="error",
        verbose="ERROR",
    )
    if len(epochs) != len(events):
        raise ValueError(
            f"{task} epoch extraction kept {len(epochs)} of {len(events)} events; "
            "do not silently drop trials"
        )
    return (
        epochs.get_data(copy=True).astype(np.float32, copy=False),
        epochs.metadata.reset_index(drop=True),
        epochs.times.copy(),
    )


def _event_alignment(
    event_path: Path,
    events: pd.DataFrame,
    source_rate: float,
) -> dict[str, object]:
    """Check BIDS event samples against onsets and the source EEG rate."""
    if "sample" not in events.columns:
        raise ValueError(f"{event_path} has no sample column for timing validation")
    provided = events["sample"].to_numpy(dtype=np.int64)
    expected = np.rint(events["onset"].to_numpy(dtype=float) * source_rate).astype(np.int64)
    differences = provided - expected
    return {
        "rows": int(differences.size),
        "exact_rows": int(np.count_nonzero(differences == 0)),
        "max_absolute_difference_samples": (
            int(np.max(np.abs(differences))) if differences.size else 0
        ),
    }


def _events_sidecar(event_path: Path) -> Path:
    """Find the EEG JSON sidecar paired with an events table."""
    stem = event_path.name.replace("_events.tsv", "")
    sidecar = event_path.with_name(f"{stem}_eeg.json")
    if not sidecar.is_file():
        raise FileNotFoundError(f"EEG JSON sidecar not found: {sidecar}")
    return sidecar


def _sha256(path: Path) -> str:
    """Hash a small metadata file to invalidate stale epoch caches."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _cache_metadata_path(cache_path: Path) -> Path:
    """Return the matching JSON provenance path for an NPZ cache."""
    return cache_path.with_suffix(".json")


def _cache_matches_sources(
    cache_path: Path,
    event_path: Path,
    fif_files: Sequence[Path],
) -> bool:
    """Reuse a cache only when all recorded source identities still match."""
    metadata_path = _cache_metadata_path(cache_path)
    if not cache_path.is_file() or not metadata_path.is_file():
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded = metadata
    return (
        recorded.get("events_sha256") == _sha256(event_path)
        and recorded.get("sidecar_sha256") == _sha256(_events_sidecar(event_path))
        and recorded.get("fif_files")
        == [
            {"name": path.name, "bytes": path.stat().st_size}
            for path in fif_files
        ]
    )


def _load_cache(cache_path: Path) -> SessionCache:
    """Load one validated session cache without opening source EEG."""
    with np.load(cache_path, allow_pickle=False) as saved:
        provenance = json.loads(
            _cache_metadata_path(cache_path).read_text(encoding="utf-8")
        )
        return SessionCache(
            participant=str(saved["participant"].item()),
            session=str(saved["session"].item()),
            perception_epochs=saved["perception_epochs"],
            perception_labels=saved["perception_labels"],
            perception_complexity=saved["perception_complexity"],
            perception_onsets=saved["perception_onsets"],
            perception_times=saved["perception_times"],
            imagination_epochs=saved["imagination_epochs"],
            imagination_labels=saved["imagination_labels"],
            imagination_complexity=saved["imagination_complexity"],
            imagination_onsets=saved["imagination_onsets"],
            imagination_times=saved["imagination_times"],
            channel_names=tuple(str(value) for value in saved["channel_names"]),
            posterior_channels=tuple(
                str(value) for value in saved["posterior_channels"]
            ),
            provenance=provenance,
        )


def _prepare_session(
    dataset_root: Path,
    cache_dir: Path,
    participant: str,
    session: str,
    expected_channels: tuple[str, ...] | None,
) -> SessionCache:
    """Filter, resample, validate, and cache one real participant-session."""
    event_path, fif_path, fif_files = _source_files(
        dataset_root, participant, session
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{participant}_{session}.npz"
    if _cache_matches_sources(cache_path, event_path, fif_files):
        cache = _load_cache(cache_path)
        if expected_channels is not None and cache.channel_names != expected_channels:
            raise ValueError(
                f"Channel order differs in cached session {participant}/{session}"
            )
        return cache
    if cache_path.exists() or _cache_metadata_path(cache_path).exists():
        raise RuntimeError(
            f"Stale or incomplete cache exists for {participant}/{session}: "
            f"{cache_path}; preserve it and resolve its provenance before rebuilding"
        )

    all_events = pd.read_csv(event_path, sep="\t")
    sidecar_path = _events_sidecar(event_path)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    perception_rows = all_events.loc[
        all_events["trial_type"].map(
            partial(_is_event_task, task="perception")
        )
    ].copy()
    alignment = _event_alignment(
        event_path,
        perception_rows,
        float(sidecar["SamplingFrequency"]),
    )
    if alignment["exact_rows"] != alignment["rows"]:
        raise ValueError(
            f"Event sample/onset alignment failed for {participant}/{session}: "
            f"{alignment}"
        )
    perception_events, perception_event_id = _read_task_events(
        event_path, "perception"
    )
    imagination_events, imagination_event_id = _read_task_events(
        event_path, "imagination"
    )

    temp_file = tempfile.NamedTemporaryFile(
        prefix=f"mne-{participant}-{session}-",
        suffix=".dat",
        dir=cache_dir,
        delete=False,
    )
    preload_path = Path(temp_file.name)
    temp_file.close()
    preload_path.unlink()
    raw: mne.io.BaseRaw | None = None
    try:
        raw = mne.io.read_raw_fif(
            fif_path,
            preload=str(preload_path),
            verbose="ERROR",
        )
        source_rate = float(raw.info["sfreq"])
        source_highpass = float(raw.info["highpass"])
        source_lowpass = float(raw.info["lowpass"])
        if source_rate != float(sidecar["SamplingFrequency"]):
            raise ValueError(
                f"Event sidecar rate {sidecar['SamplingFrequency']} does not match "
                f"FIF rate {source_rate} in {participant}/{session}"
            )
        channel_types = raw.get_channel_types()
        eeg_channels = tuple(
            name
            for name, kind in zip(raw.ch_names, channel_types)
            if kind == "eeg"
        )
        if len(eeg_channels) != len(set(eeg_channels)):
            raise ValueError(f"Duplicate EEG channel names in {participant}/{session}")
        if expected_channels is not None and set(eeg_channels) != set(expected_channels):
            missing = sorted(set(expected_channels).difference(eeg_channels))
            extra = sorted(set(eeg_channels).difference(expected_channels))
            raise ValueError(
                f"EEG channel set differs in {participant}/{session}; "
                f"missing={missing}, extra={extra}"
            )
        posterior_channels = _posterior_channels(raw, eeg_channels)
        if len(posterior_channels) != 39:
            raise ValueError(
                f"Locked posterior rule selected {len(posterior_channels)} channels "
                f"in {participant}/{session}, expected 39"
            )
        canonical_channels = (
            expected_channels if expected_channels is not None else tuple(sorted(eeg_channels))
        )
        pick_indices = np.asarray(
            [raw.ch_names.index(name) for name in canonical_channels], dtype=int
        )
        if raw.info["lowpass"] > 30.0:
            raw.filter(
                l_freq=None,
                h_freq=30.0,
                picks=pick_indices,
                n_jobs=1,
                verbose="ERROR",
            )
        raw.resample(TARGET_RATE, npad="auto", n_jobs=1, verbose="ERROR")
        if float(raw.info["sfreq"]) != TARGET_RATE:
            raise ValueError(f"Resampling failed for {participant}/{session}")
        picks = np.asarray(
            [raw.ch_names.index(name) for name in canonical_channels], dtype=int
        )
        perception_data, perception_metadata, perception_times = _make_epochs(
            raw,
            perception_events,
            perception_event_id,
            "perception",
            picks,
        )
        imagination_data, imagination_metadata, imagination_times = _make_epochs(
            raw,
            imagination_events,
            imagination_event_id,
            "imagination",
            picks,
        )
        provenance: dict[str, object] = {
            "participant": participant,
            "session": session,
            "dataset": "ds004306",
            "dataset_version": "1.0.1",
            "events_path": str(event_path),
            "events_sha256": _sha256(event_path),
            "sidecar_sha256": _sha256(sidecar_path),
            "fif_files": [
                {"name": path.name, "bytes": path.stat().st_size}
                for path in fif_files
            ],
            "event_alignment": alignment,
            "source_sampling_rate_hz": source_rate,
            "source_highpass_hz": source_highpass,
            "source_lowpass_hz": source_lowpass,
            "applied_lowpass_hz": 30.0,
            "analysis_sampling_rate_hz": TARGET_RATE,
            "channels": list(canonical_channels),
            "channel_count": len(canonical_channels),
            "posterior_channels": list(posterior_channels),
            "posterior_channel_count": len(posterior_channels),
            "perception_epoch_seconds": [-0.5, 3.0],
            "imagination_epoch_seconds": [0.0, 4.0],
            "perception_class_counts": {
                label: int(np.count_nonzero(perception_metadata["label"] == label))
                for label in CLASS_NAMES
            },
            "imagination_class_counts": {
                label: int(np.count_nonzero(imagination_metadata["label"] == label))
                for label in CLASS_NAMES
            },
            "synthetic_data_used": False,
        }
        np.savez_compressed(
            cache_path,
            participant=np.asarray(participant),
            session=np.asarray(session),
            perception_epochs=perception_data,
            perception_labels=perception_metadata["label"].to_numpy(dtype=str),
            perception_complexity=perception_metadata["complexity"].to_numpy(dtype=str),
            perception_onsets=perception_metadata["onset"].to_numpy(dtype=float),
            perception_times=perception_times,
            imagination_epochs=imagination_data,
            imagination_labels=imagination_metadata["label"].to_numpy(dtype=str),
            imagination_complexity=imagination_metadata["complexity"].to_numpy(dtype=str),
            imagination_onsets=imagination_metadata["onset"].to_numpy(dtype=float),
            imagination_times=imagination_times,
            channel_names=np.asarray(canonical_channels, dtype=str),
            posterior_channels=np.asarray(posterior_channels, dtype=str),
        )
        _cache_metadata_path(cache_path).write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        return SessionCache(
            participant=participant,
            session=session,
            perception_epochs=perception_data,
            perception_labels=perception_metadata["label"].to_numpy(dtype=str),
            perception_complexity=perception_metadata["complexity"].to_numpy(dtype=str),
            perception_onsets=perception_metadata["onset"].to_numpy(dtype=float),
            perception_times=perception_times,
            imagination_epochs=imagination_data,
            imagination_labels=imagination_metadata["label"].to_numpy(dtype=str),
            imagination_complexity=imagination_metadata["complexity"].to_numpy(dtype=str),
            imagination_onsets=imagination_metadata["onset"].to_numpy(dtype=float),
            imagination_times=imagination_times,
            channel_names=canonical_channels,
            posterior_channels=posterior_channels,
            provenance=provenance,
        )
    finally:
        if raw is not None:
            raw.close()
        del raw
        gc.collect()
        if preload_path.exists():
            preload_path.unlink()


def _window_mask(times: np.ndarray, start: float, end: float) -> np.ndarray:
    """Return sample indices within the plan's inclusive time interval."""
    selected = np.flatnonzero((times >= start - 1e-9) & (times <= end + 1e-9))
    if selected.size == 0:
        raise ValueError(f"No samples fall in window [{start}, {end}] seconds")
    return selected


def _feature_cache(
    epochs: np.ndarray,
    times: np.ndarray,
    all_channels: tuple[str, ...],
    posterior_channels: tuple[str, ...],
) -> dict[tuple[str, str], np.ndarray]:
    """Extract deterministic time/channel views; learned transforms stay fold-local."""
    channel_indices = {
        "all": np.asarray([all_channels.index(name) for name in all_channels]),
        "posterior": np.asarray(
            [all_channels.index(name) for name in posterior_channels]
        ),
    }
    feature_cache: dict[tuple[str, str], np.ndarray] = {}
    for window_id, start, end in WINDOWS:
        time_indices = _window_mask(times, start, end)
        for channel_set, picks in channel_indices.items():
            selected = epochs[:, picks, :][:, :, time_indices]
            if selected.shape[2] < 2:
                raise ValueError(
                    f"Window {window_id} has fewer than two samples at 64 Hz"
                )
            feature_cache[(window_id, channel_set)] = (
                selected
            )
    return feature_cache


def _candidate_matrix(
    feature_cache: dict[tuple[str, str], np.ndarray],
    candidate: Candidate,
) -> np.ndarray:
    """Return epoch-shaped input for Riemannian models and flat input otherwise."""
    values = feature_cache[(candidate.window_id, candidate.channel_set)]
    if candidate.model_kind == "riemann":
        return values
    return values.reshape(values.shape[0], -1)


def _estimator(candidate: Candidate, seed: int):
    """Build a candidate estimator with every learned transform inside its fold."""
    if candidate.model_kind == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=float(candidate.regularization),
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
    if candidate.model_kind == "lda":
        return make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        )
    if candidate.model_kind == "riemann":
        return make_pipeline(
            XdawnCovariances(nfilter=4, estimator="lwf"),
            TangentSpace(),
            LogisticRegression(
                C=float(candidate.regularization),
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
    raise ValueError(f"Unknown locked model family: {candidate.model_kind}")


def _candidate_inner_score(
    candidate: Candidate,
    features: np.ndarray,
    labels: np.ndarray,
    inner_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> float:
    """Score one candidate by mean inner-fold balanced accuracy."""
    scores: list[float] = []
    for train_indices, validation_indices in inner_splits:
        model = _estimator(candidate, seed)
        balanced_train = balanced_training_indices(
            labels,
            train_indices,
            seed=seed,
        )
        model.fit(features[balanced_train], labels[balanced_train])
        predicted = model.predict(features[validation_indices])
        scores.append(
            float(
                balanced_accuracy_score(
                    labels[validation_indices],
                    predicted,
                )
            )
        )
    return float(np.mean(scores))


def _fit_predict(
    candidate: Candidate,
    features: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fit one selected candidate on outer training data and predict its test block."""
    model = _estimator(candidate, seed)
    balanced_train = balanced_training_indices(
        labels,
        train_indices,
        seed=seed,
    )
    model.fit(features[balanced_train], labels[balanced_train])
    return model.predict(features[test_indices])


def _baseline_category_check(
    cache: SessionCache,
    seed: int,
) -> dict[str, object]:
    """Evaluate pre-stimulus class decoding with a fixed logistic baseline."""
    baseline_indices = np.flatnonzero(
        (cache.perception_times >= -0.5 - 1e-9)
        & (cache.perception_times < 0.0 - 1e-9)
    )
    features = cache.perception_epochs[:, :, baseline_indices].reshape(
        len(cache.perception_labels), -1
    )
    labels = cache.perception_labels
    splits = _time_block_splits(
        labels,
        n_splits=5,
        min_test_per_class=5,
        gap_trials=GAP_TRIALS,
        seed=seed,
    )
    predictions: list[tuple[np.ndarray, np.ndarray]] = []
    fold_scores: list[float] = []
    for train_indices, test_indices, _, _ in splits:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
        balanced_train = balanced_training_indices(
            labels,
            train_indices,
            seed=seed,
        )
        model.fit(features[balanced_train], labels[balanced_train])
        predicted = model.predict(features[test_indices])
        predictions.append((test_indices, predicted))
        fold_scores.append(
            float(balanced_accuracy_score(labels[test_indices], predicted))
        )
    rng = np.random.default_rng(seed + 3000)
    null_scores: list[float] = []
    for _ in range(PERMUTATION_COUNT):
        scores = []
        for test_indices, predicted in predictions:
            permuted = rng.permutation(labels[test_indices])
            scores.append(float(balanced_accuracy_score(permuted, predicted)))
        null_scores.append(float(np.mean(scores)))
    evaluated = np.sort(np.concatenate([test for test, _ in predictions]))
    predicted_all = np.concatenate([pred for _, pred in predictions])
    true_all = labels[evaluated]
    return {
        "balanced_accuracy": float(np.mean(fold_scores)),
        "accuracy": float(accuracy_score(true_all, predicted_all)),
        "chance_level": CHANCE_LEVEL,
        "fold_count": len(splits),
        "fold_balanced_accuracy": fold_scores,
        "gap_trials": GAP_TRIALS,
        "tested_trials": int(evaluated.size),
        "excluded_trials": int(labels.size - evaluated.size),
        "permutation_count": PERMUTATION_COUNT,
        "permutation_null_mean_balanced_accuracy": float(np.mean(null_scores)),
    }


def _baseline_vs_stimulus_check(
    cache: SessionCache,
    seed: int,
) -> dict[str, object]:
    """Classify paired equal-length baseline/stimulus windows without pair leakage."""
    baseline_indices = _window_mask(cache.perception_times, -0.5, -1.0 / TARGET_RATE)
    stimulus_indices = _window_mask(cache.perception_times, 0.0, 0.5 - 1.0 / TARGET_RATE)
    baseline = cache.perception_epochs[:, :, baseline_indices]
    stimulus = cache.perception_epochs[:, :, stimulus_indices]
    if baseline.shape != stimulus.shape:
        raise ValueError(
            f"Paired baseline/stimulus windows differ in shape: "
            f"{baseline.shape} versus {stimulus.shape}"
        )
    pair_count = baseline.shape[0]
    features = np.empty((2 * pair_count, baseline.shape[1] * baseline.shape[2]), dtype=np.float32)
    features[0::2] = baseline.reshape(pair_count, -1)
    features[1::2] = stimulus.reshape(pair_count, -1)
    labels = np.tile(np.asarray(["baseline", "stimulus"]), pair_count)
    splits = contiguous_pair_splits(
        pair_count,
        n_splits=5,
        gap_pairs=GAP_TRIALS,
    )
    fold_scores: list[float] = []
    true_parts: list[np.ndarray] = []
    predicted_parts: list[np.ndarray] = []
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
        predicted = model.predict(features[test_indices])
        true_parts.append(labels[test_indices])
        predicted_parts.append(predicted)
        fold_scores.append(
            float(balanced_accuracy_score(labels[test_indices], predicted))
        )
    true = np.concatenate(true_parts)
    predicted = np.concatenate(predicted_parts)
    return {
        "balanced_accuracy": float(np.mean(fold_scores)),
        "accuracy": float(accuracy_score(true, predicted)),
        "chance_level": 0.5,
        "trial_pairs": pair_count,
        "fold_count": len(splits),
        "fold_balanced_accuracy": fold_scores,
        "gap_pairs": GAP_TRIALS,
        "window_seconds_each": 0.5,
    }


def _evaluate_session(
    cache: SessionCache,
    *,
    seed: int,
    sanity_checks: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run fixed nested blocked selection and attach the locked sanity checks."""
    labels = cache.perception_labels
    features = _feature_cache(
        cache.perception_epochs,
        cache.perception_times,
        cache.channel_names,
        cache.posterior_channels,
    )
    candidates = _analysis_candidates()
    nested = nested_contiguous_splits(
        labels,
        outer_n_splits=5,
        outer_min_test_per_class=5,
        inner_n_splits=5,
        inner_min_test_per_class=2,
        gap_trials=GAP_TRIALS,
        seed=seed,
    )
    fold_reports: list[dict[str, object]] = []
    time_reports: dict[str, list[float]] = {
        window_id: [] for window_id in SLIDING_WINDOW_IDS
    }
    fold_predictions: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_index, (outer_train, outer_test, inner_splits) in enumerate(nested):
        candidate_scores: dict[str, float] = {}
        for candidate in candidates:
            matrix = _candidate_matrix(features, candidate)
            candidate_scores[candidate.candidate_id] = _candidate_inner_score(
                candidate,
                matrix,
                labels,
                inner_splits,
                seed + fold_index,
            )
        candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
        selected_candidate_id = min(
            candidate_scores,
            key=partial(_candidate_rank, scores=candidate_scores),
        )
        selected_candidate = candidate_by_id[selected_candidate_id]
        selected_features = _candidate_matrix(features, selected_candidate)
        selected_predictions = _fit_predict(
            selected_candidate,
            selected_features,
            labels,
            outer_train,
            outer_test,
            seed + fold_index,
        )
        fold_predictions.append((outer_test, selected_predictions))
        fold_ba = float(
            balanced_accuracy_score(labels[outer_test], selected_predictions)
        )
        fold_acc = float(accuracy_score(labels[outer_test], selected_predictions))
        fold_reports.append(
            {
                "fold": fold_index,
                "selected_candidate": selected_candidate_id,
                "selected_inner_balanced_accuracy": candidate_scores[
                    selected_candidate_id
                ],
                "outer_balanced_accuracy": fold_ba,
                "outer_accuracy": fold_acc,
                "test_trials": int(outer_test.size),
                "trials_per_class": {
                    label: int(np.count_nonzero(labels[outer_test] == label))
                    for label in CLASS_NAMES
                },
                "inner_fold_count": len(inner_splits),
            }
        )
        for window_id in SLIDING_WINDOW_IDS:
            window_candidate_ids = [
                candidate_id
                for candidate_id in candidate_scores
                if candidate_by_id[candidate_id].window_id == window_id
            ]
            best_window_id = min(
                window_candidate_ids,
                key=partial(_candidate_rank, scores=candidate_scores),
            )
            window_candidate = candidate_by_id[best_window_id]
            window_prediction = _fit_predict(
                window_candidate,
                _candidate_matrix(features, window_candidate),
                labels,
                outer_train,
                outer_test,
                seed + fold_index,
            )
            time_reports[window_id].append(
                float(balanced_accuracy_score(labels[outer_test], window_prediction))
            )

    evaluated_indices = np.sort(
        np.concatenate([test_indices for test_indices, _ in fold_predictions])
    )
    predicted = np.concatenate([predictions for _, predictions in fold_predictions])
    tested_labels = labels[evaluated_indices]
    complexity = cache.perception_complexity[evaluated_indices]
    class_accuracy = {
        label: float(np.mean(predicted[tested_labels == label] == label))
        for label in CLASS_NAMES
    }
    complexity_accuracy = {
        level: float(np.mean(predicted[complexity == level] == tested_labels[complexity == level]))
        for level in sorted(set(complexity.tolist()))
    }
    rng = np.random.default_rng(seed + 4000)
    permutation_scores: list[float] = []
    for _ in range(PERMUTATION_COUNT):
        fold_scores = []
        for test_indices, fold_predicted in fold_predictions:
            shuffled = rng.permutation(labels[test_indices])
            fold_scores.append(
                float(balanced_accuracy_score(shuffled, fold_predicted))
            )
        permutation_scores.append(float(np.mean(fold_scores)))
    return {
        "participant": cache.participant,
        "session": cache.session,
        "channel_count": len(cache.channel_names),
        "posterior_channel_count": len(cache.posterior_channels),
        "posterior_channels": list(cache.posterior_channels),
        "perception_trial_counts": {
            label: int(np.count_nonzero(labels == label)) for label in CLASS_NAMES
        },
        "fold_count": len(fold_reports),
        "gap_trials": GAP_TRIALS,
        "tested_trials": int(evaluated_indices.size),
        "excluded_trials": int(labels.size - evaluated_indices.size),
        "accuracy": float(np.mean([fold["outer_accuracy"] for fold in fold_reports])),
        "balanced_accuracy": float(
            np.mean([fold["outer_balanced_accuracy"] for fold in fold_reports])
        ),
        "class_accuracy": class_accuracy,
        "complexity_accuracy": complexity_accuracy,
        "folds": fold_reports,
        "permutation_count": PERMUTATION_COUNT,
        "permutation_null_mean_balanced_accuracy": float(np.mean(permutation_scores)),
        "baseline_category_check": (
            sanity_checks["baseline_category_check"]
            if sanity_checks is not None
            else _baseline_category_check(cache, seed)
        ),
        "baseline_vs_stimulus_check": (
            sanity_checks["baseline_vs_stimulus_check"]
            if sanity_checks is not None
            else _baseline_vs_stimulus_check(cache, seed)
        ),
        "time_resolved_fold_balanced_accuracy": time_reports,
    }


def _leave_one_session_out(
    training_cache: SessionCache,
    test_cache: SessionCache,
    *,
    seed: int,
) -> dict[str, object]:
    """Select on one session and evaluate once on the participant's other session."""
    if training_cache.channel_names != test_cache.channel_names:
        raise ValueError(
            "Leave-one-session-out channel order differs for "
            f"{training_cache.participant}"
        )
    labels = training_cache.perception_labels
    inner_splits = _time_block_splits(
        labels,
        n_splits=5,
        min_test_per_class=2,
        gap_trials=GAP_TRIALS,
        seed=seed,
    )
    train_features = _feature_cache(
        training_cache.perception_epochs,
        training_cache.perception_times,
        training_cache.channel_names,
        training_cache.posterior_channels,
    )
    test_features = _feature_cache(
        test_cache.perception_epochs,
        test_cache.perception_times,
        test_cache.channel_names,
        test_cache.posterior_channels,
    )
    candidates = _analysis_candidates()
    scores: dict[str, float] = {}
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for candidate in candidates:
        scores[candidate.candidate_id] = _candidate_inner_score(
            candidate,
            _candidate_matrix(train_features, candidate),
            labels,
            [(train, test) for train, test, _, _ in inner_splits],
            seed,
        )
    selected_id = min(scores, key=partial(_candidate_rank, scores=scores))
    selected = by_id[selected_id]
    balanced_train = balanced_training_indices(
        labels,
        np.arange(labels.size),
        seed=seed,
    )
    model = _estimator(selected, seed)
    model.fit(
        _candidate_matrix(train_features, selected)[balanced_train],
        labels[balanced_train],
    )
    test_labels = test_cache.perception_labels
    predictions = model.predict(_candidate_matrix(test_features, selected))
    return {
        "training_session": training_cache.session,
        "test_session": test_cache.session,
        "selected_candidate": selected_id,
        "selected_inner_balanced_accuracy": scores[selected_id],
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(test_labels, predictions)
        ),
        "test_trial_counts": {
            label: int(np.count_nonzero(test_labels == label))
            for label in CLASS_NAMES
        },
        "training_inner_fold_count": len(inner_splits),
        "training_gap_trials": GAP_TRIALS,
    }


def _summarize_development(
    participant_reports: list[dict[str, object]],
    seed: int,
) -> dict[str, object]:
    """Compute the prespecified participant-level H1 group test and interval."""
    values = np.asarray(
        [float(report["balanced_accuracy"]) for report in participant_reports],
        dtype=float,
    )
    if values.size < 2:
        raise ValueError("At least two development participants are required")
    test = ttest_1samp(values, popmean=CHANCE_LEVEL, alternative="greater")
    rng = np.random.default_rng(seed)
    bootstrap = np.mean(
        rng.choice(values, size=(10000, values.size), replace=True),
        axis=1,
    )
    group_mean = float(values.mean())
    p_value = float(test.pvalue)
    permutation_values = [
        float(report["permutation_null_mean_balanced_accuracy"])
        for report in participant_reports
    ]
    return {
        "participant_count": int(values.size),
        "participant_balanced_accuracies": values.tolist(),
        "participant_permutation_null_means": permutation_values,
        "group_permutation_null_mean_balanced_accuracy": float(
            np.mean(permutation_values)
        ),
        "mean_balanced_accuracy": group_mean,
        "chance_level": CHANCE_LEVEL,
        "one_sided_one_sample_t_test": {
            "t_statistic": float(test.statistic),
            "p_value": p_value,
            "alpha": 0.05,
        },
        "bootstrap_95_percentile_ci": [
            float(value) for value in np.percentile(bootstrap, [2.5, 97.5])
        ],
        "h1_gate_passed": bool(group_mean > CHANCE_LEVEL and p_value < 0.05),
        "interpretation": (
            "H1 development positive control passed."
            if group_mean > CHANCE_LEVEL and p_value < 0.05
            else "Three-class perception decoding was not achieved with this fixed data/pipeline."
        ),
        "synthetic_data_used": False,
    }


def _plot_time_resolved(
    participants: Sequence[dict[str, object]],
    output_path: Path,
) -> None:
    """Plot fixed sliding-window participant scores and group means."""
    starts = np.asarray([window[1] for window in WINDOWS if window[0] in SLIDING_WINDOW_IDS])
    ends = np.asarray([window[2] for window in WINDOWS if window[0] in SLIDING_WINDOW_IDS])
    midpoints = (starts + ends) / 2.0
    participant_values = []
    for participant in participants:
        by_window = participant["time_resolved_balanced_accuracy"]
        participant_values.append(
            [
                float(by_window[window_id])
                for window_id in SLIDING_WINDOW_IDS
            ]
        )
    scores = np.asarray(participant_values, dtype=float)
    figure, axis = plt.subplots(figsize=(9, 5))
    for row in scores:
        axis.plot(midpoints, row, color="0.65", alpha=0.7, linewidth=1)
        axis.scatter(midpoints, row, color="0.45", s=20)
    axis.plot(
        midpoints,
        scores.mean(axis=0),
        color="tab:blue",
        marker="o",
        linewidth=2.5,
        label="Development participant mean",
    )
    axis.axhline(CHANCE_LEVEL, color="black", linestyle="--", label="1/3 chance")
    axis.set(
        xlabel="Window midpoint after picture onset (seconds)",
        ylabel="Balanced accuracy",
        title="Nested time-resolved perception decoding (development only)",
        ylim=(0.0, 1.0),
    )
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_development_analysis(
    repository_root: Path,
    *,
    participant_split_path: Path | None = None,
    dataset_root: Path | None = None,
    cache_dir: Path | None = None,
    results_dir: Path | None = None,
    sanity_checks_reviewed_and_passed: bool = False,
) -> dict[str, object]:
    """Run the v2 sanity gate and require its pass before any H1 search."""
    repository_root = Path(repository_root).resolve()
    require_analysis_plan_lock(repository_root)
    participant_split_path = participant_split_path or (
        repository_root / "configs" / "participant_split.json"
    )
    dataset_root = dataset_root or repository_root / "data" / "ds004306"
    cache_dir = cache_dir or (
        repository_root / "data" / "cache" / "ds004306" / "time_domain_v1"
    )
    results_dir = results_dir or repository_root / "results" / "time_domain"
    split = json.loads(participant_split_path.read_text(encoding="utf-8"))
    development = tuple(split["development"])
    confirmatory = set(split["confirmatory"])
    if set(development).intersection(confirmatory):
        raise ValueError("Participant split overlaps")
    if any(canonical_participant_id(value) in confirmatory for value in development):
        raise ValueError("Development list contains a confirmatory participant")
    seed = int(split["seed"])
    from .development_diagnostics import run_development_diagnostics

    diagnostics = run_development_diagnostics(
        repository_root,
        dataset_root=Path(dataset_root),
        cache_dir=Path(cache_dir),
        seed=seed,
    )
    if diagnostics["plan_tag"] != ANALYSIS_PLAN_TAG:
        raise RuntimeError("Development diagnostics did not use the locked v2 plan")
    if diagnostics["v2_sanity_gate"]["plan_tag"] != ANALYSIS_PLAN_TAG:
        raise RuntimeError("Development sanity gate did not use the locked v2 plan")
    diagnostic_participants = {
        str(session["participant"]) for session in diagnostics["sessions"].values()
    }
    if diagnostic_participants != set(development):
        raise ValueError(
            "Participant split does not match the fixed v2 development cohort"
        )
    v2_sanity_gate = diagnostics["v2_sanity_gate"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    sanity_report = {
        "analysis": "development-only v2 perception sanity preflight",
        "dataset": "OpenNeuro ds004306",
        "dataset_version": "1.0.1",
        "plan_tag": ANALYSIS_PLAN_TAG,
        "development_participants": list(development),
        "confirmatory_data_accessed": False,
        "synthetic_data_used": False,
        "h1_search_run": False,
        "sanity_checks_reviewed_and_passed": bool(
            sanity_checks_reviewed_and_passed and v2_sanity_gate["passed"]
        ),
        "v2_sanity_gate": v2_sanity_gate,
    }
    (results_dir / "development_sanity_checks.json").write_text(
        json.dumps(sanity_report, indent=2), encoding="utf-8"
    )
    if not sanity_checks_reviewed_and_passed:
        return sanity_report
    if not v2_sanity_gate["passed"]:
        raise RuntimeError(
            "H1/H2 remain blocked because the locked v2 development sanity gate failed: "
            + ", ".join(v2_sanity_gate["group"]["failed_checks"])
        )

    eligible_session_keys = {
        (str(session["participant"]), str(session["session"]))
        for session in v2_sanity_gate["sessions"]
        if session["eligible_for_h1_h2"]
    }
    sanity_checks_by_session: dict[tuple[str, str], dict[str, object]] = {}
    for key, session_report in diagnostics["sessions"].items():
        participant, session = key.split("/", 1)
        if (participant, session) not in eligible_session_keys:
            continue
        scores = session_report["scores"]
        baseline_check = dict(scores["controls"]["baseline_eeg_3class"])
        baseline_check.pop("null_scores", None)
        sanity_checks_by_session[(participant, session)] = {
            "baseline_category_check": baseline_check,
            "baseline_vs_stimulus_check": scores["baseline_vs_stimulus"],
        }

    caches: dict[str, list[SessionCache]] = {}
    canonical_channels: tuple[str, ...] | None = None
    for session_key in diagnostics["fixed_development_sessions"]:
        participant_id, session_id = session_key.split("/", 1)
        if (participant_id, session_id) not in eligible_session_keys:
            continue
        cache = _prepare_session(
            Path(dataset_root),
            Path(cache_dir),
            participant_id,
            session_id,
            canonical_channels,
        )
        if canonical_channels is None:
            canonical_channels = cache.channel_names
        caches.setdefault(participant_id, []).append(cache)

    participant_reports: list[dict[str, object]] = []
    for participant in development:
        if participant not in caches:
            continue
        session_reports = [
            _evaluate_session(
                cache,
                seed=seed,
                sanity_checks=sanity_checks_by_session[(participant, cache.session)],
            )
            for cache in caches[participant]
        ]
        session_balanced = [
            float(report["balanced_accuracy"]) for report in session_reports
        ]
        session_accuracy = [float(report["accuracy"]) for report in session_reports]
        time_means = {
            window_id: float(
                np.mean(
                    [
                        np.mean(report["time_resolved_fold_balanced_accuracy"][window_id])
                        for report in session_reports
                    ]
                )
            )
            for window_id in SLIDING_WINDOW_IDS
        }
        leave_one_session_out = []
        if len(caches[participant]) > 1:
            for train_index, test_index in (
                (0, 1),
                (1, 0),
            ):
                leave_one_session_out.append(
                    _leave_one_session_out(
                        caches[participant][train_index],
                        caches[participant][test_index],
                        seed=seed + 5000 + train_index,
                    )
                )
        participant_reports.append(
            {
                "participant": participant,
                "sessions": session_reports,
                "balanced_accuracy": float(np.mean(session_balanced)),
                "accuracy": float(np.mean(session_accuracy)),
                "permutation_null_mean_balanced_accuracy": float(
                    np.mean(
                        [
                            float(report["permutation_null_mean_balanced_accuracy"])
                            for report in session_reports
                        ]
                    )
                ),
                "time_resolved_balanced_accuracy": time_means,
                "leave_one_session_out": leave_one_session_out,
            }
        )
    group = _summarize_development(participant_reports, seed=seed)
    report = {
        "analysis": "locked development-only stimulus-locked time-domain perception",
        "dataset": "OpenNeuro ds004306",
        "dataset_version": "1.0.1",
        "plan_tag": ANALYSIS_PLAN_TAG,
        "development_participants": list(development),
        "confirmatory_data_accessed": False,
        "synthetic_data_used": False,
        "h1_search_run": True,
        "sanity_checks_reviewed_and_passed": True,
        "v2_sanity_gate": v2_sanity_gate,
        "participants": participant_reports,
        "group_inference": group,
    }
    (results_dir / "development_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (results_dir / "development_gate.json").write_text(
        json.dumps(group, indent=2), encoding="utf-8"
    )
    _plot_time_resolved(
        participant_reports,
        results_dir / "time_resolved_development.png",
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run the v2 sanity gate; H1 requires a passing gate and explicit review."""
    parser = argparse.ArgumentParser(
        description="Run v2 development sanity checks; H1 requires a passing gate."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--sanity-checks-reviewed-and-passed",
        action="store_true",
        help=(
            "Run H1 only after the v2 group gate passes and the saved checks have "
            "been reviewed; this cannot override a failed gate."
        ),
    )
    args = parser.parse_args(argv)
    report = run_development_analysis(
        args.repository_root,
        sanity_checks_reviewed_and_passed=args.sanity_checks_reviewed_and_passed,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["v2_sanity_gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
