"""Run every model on every dataset and collect the results in one table.

Evaluation is within-subject stratified k-fold cross-validation: calibrate on
some of a subject's trials, test on the held-out ones. This mirrors real use,
where each user records a short calibration session first.
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm

from .config import Config
from .datasets import EEGDataset, load_dataset
from .metrics import itr_bits_per_min
from .models import make_model
from .signal_utils import crop_window, pick_channels, subset_classes

logger = logging.getLogger(__name__)


@dataclass
class CVResult:
    """Outcome of cross-validating one model on one subject/condition."""

    acc: float = np.nan
    fit_s: float = 0.0       # total training time over all folds
    predict_s: float = 0.0   # total prediction time over all folds
    error: str = ""          # non-empty if the model crashed


def _cross_validate(model_name: str, X: np.ndarray, y: np.ndarray, freqs: np.ndarray,
                    fs: float, n_folds: int, cfg: Config) -> CVResult:
    """Mean held-out accuracy of one model. Any exception is captured in
    ``error`` so that one broken model never stops the whole benchmark."""
    result = CVResult()
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=cfg.seed)
    accuracies = []
    try:
        for train, test in splitter.split(X, y):
            # Refit a fresh model on each fold so held-out trials never leak into calibration.
            model = make_model(model_name, freqs, fs, len(freqs), cfg)
            # Keep calibration and inference costs separate for the report.
            t0 = time.time()
            model.fit(X[train], y[train])
            t1 = time.time()
            predictions = model.predict(X[test])
            t2 = time.time()
            accuracies.append(float((predictions == y[test]).mean()))
            result.fit_s += t1 - t0
            result.predict_s += t2 - t1
        result.acc = float(np.mean(accuracies))
    except Exception as exc:  # noqa: BLE001 - deliberate: record and continue
        result.error = repr(exc)[:120]
        logger.warning("%s failed: %s", model_name, result.error)
    return result


def run_benchmark(data: EEGDataset, cfg: Config) -> pd.DataFrame:
    """Benchmark all configured models on a single dataset.

    Returns one row per (subject, model, channel set, window length, number of
    targets) with accuracy, ITR and timing.
    """
    fs = data.fs
    latency = cfg.latency_s if data.latency_s is None else data.latency_s

    # Resolve each channel set once; drop sets this dataset cannot provide.
    channel_idx: Dict[str, List[int]] = {}
    for set_name, wanted in cfg.channel_sets.items():
        try:
            channel_idx[set_name], _ = pick_channels(data.ch_names, wanted)
        except ValueError as exc:
            logger.warning("[skip] %s on %s: %s", set_name, data.name, exc)

    subjects = np.unique(data.subject)
    conditions = list(itertools.product(channel_idx, cfg.windows_s, cfg.n_classes_list, subjects))
    window_cache: Dict[Tuple[str, float], Optional[np.ndarray]] = {}
    rows = []

    for set_name, win_s, k, subject in tqdm(conditions, desc=data.name):
        # Cut the analysis window once per (channel set, window length).
        key = (set_name, win_s)
        if key not in window_cache:
            window_cache[key] = crop_window(data.X[:, channel_idx[set_name]], fs, win_s, latency)
            if window_cache[key] is None:
                logger.warning("[skip] %s: window %.1fs (+%.2fs latency) is longer than the %.2fs epochs",
                               data.name, win_s, latency, data.X.shape[-1] / fs)
        windows = window_cache[key]
        if windows is None:
            continue

        # Trials of this subject, restricted to k targets spread over the frequency range.
        mask = data.subject == subject
        keep, labels, freqs = subset_classes(data.y[mask], data.freqs, k)
        X = windows[mask][keep]
        n_targets = len(freqs)

        # Fold count cannot exceed the number of examples in the rarest retained class.
        counts = np.bincount(labels, minlength=n_targets)
        missing_classes = np.flatnonzero(counts[:n_targets] == 0)
        if missing_classes.size:
            logger.warning(
                "[skip] %s subject %s: no trials for selected target frequencies %s",
                data.name, subject, freqs[missing_classes].tolist(),
            )
            continue
        n_folds = min(cfg.cv_folds, counts[:n_targets].min())
        if n_folds < 2:
            logger.warning("[skip] %s subject %s: too few trials per class for cross-validation",
                           data.name, subject)
            continue

        for model_name in cfg.models:
            cv = _cross_validate(model_name, X, labels, freqs, fs, n_folds, cfg)
            ok = not np.isnan(cv.acc)
            rows.append(dict(
                dataset=data.name, subject=subject, model=model_name,
                channels=set_name, n_ch=len(channel_idx[set_name]),
                window_s=win_s, n_classes=n_targets, n_trials=len(X),
                acc=cv.acc,
                # ITR's decision duration includes the configured time to shift gaze.
                itr=itr_bits_per_min(cv.acc, n_targets, win_s + cfg.gaze_s) if ok else np.nan,
                fit_s=cv.fit_s, pred_ms_per_trial=1000 * cv.predict_s / max(1, len(X)),
                error=cv.error,
            ))
    return pd.DataFrame(rows)


def run_all(cfg: Config) -> pd.DataFrame:
    """Benchmark every dataset named in ``cfg.datasets`` and stack the results.

    A dataset that fails to load (e.g. no internet for the download) is logged
    and skipped so the others still run.
    """
    frames = []
    for name in cfg.datasets:
        try:
            data = load_dataset(name, cfg)
        except Exception as exc:  # noqa: BLE001
            logger.error("could not load dataset '%s': %r", name, exc)
            continue
        frames.append(run_benchmark(data, cfg))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("no results: every dataset failed to load or produced no valid runs")
    return pd.concat(frames, ignore_index=True)
