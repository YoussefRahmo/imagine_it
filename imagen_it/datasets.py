"""Dataset loading and the dataset registry.

Every dataset is turned into the same :class:`EEGDataset` container, so models
and the benchmark never care where the data came from.

Adding your own dataset later (e.g. EPOC recordings) takes one line::

    register_npz_dataset("OurEPOC", "data/our_epoc.npz")

or, from the command line, ``python run.py --npz OurEPOC=data/our_epoc.npz``.
For a completely different format, write a loader function and decorate it
with ``@register_dataset("MyName")``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .config import EPOC14, Config

logger = logging.getLogger(__name__)


@dataclass
class EEGDataset:
    """Epoched SSVEP data in a common format."""

    name: str
    X: np.ndarray               # (trials, channels, samples)
    y: np.ndarray               # integer class per trial, 0..C-1, ordered by increasing frequency
    subject: np.ndarray         # subject id per trial
    freqs: np.ndarray           # stimulus frequency (Hz) of each class
    fs: float                   # sampling rate (Hz)
    ch_names: List[str]
    # Additional seconds to crop from each epoch. None means the benchmark uses
    # Config.latency_s directly; loaders can account for an epoch's starting offset.
    latency_s: Optional[float] = None

    def validate(self) -> None:
        """Fail early, with a clear message, if the data has the wrong shape."""
        if self.X.ndim != 3:
            raise ValueError(f"{self.name}: X must be (trials, channels, samples), got {self.X.shape}")
        n = len(self.X)
        if n == 0:
            raise ValueError(f"{self.name}: dataset must contain at least one trial")
        if self.y.ndim != 1:
            raise ValueError(f"{self.name}: labels y must be one-dimensional, with one label per trial")
        if not (len(self.y) == len(self.subject) == n):
            raise ValueError(f"{self.name}: X, y and subject must have the same number of trials")
        if self.X.shape[1] != len(self.ch_names):
            raise ValueError(f"{self.name}: {self.X.shape[1]} channels in X but {len(self.ch_names)} names")
        if not np.issubdtype(self.y.dtype, np.integer):
            raise ValueError(f"{self.name}: labels y must use an integer dtype")
        if self.y.min() < 0 or self.y.max() >= len(self.freqs):
            raise ValueError(f"{self.name}: labels must be integers in 0..{len(self.freqs) - 1}")


# --------------------------------------------------------------------------- registry
Loader = Callable[[Config], EEGDataset]
_REGISTRY: Dict[str, Loader] = {}


def register_dataset(name: str) -> Callable[[Loader], Loader]:
    """Decorator that adds a loader function to the registry under ``name``."""

    def decorator(fn: Loader) -> Loader:
        """Register ``fn`` under the enclosed name and return it unchanged."""
        _REGISTRY[name] = fn
        return fn

    return decorator


def available_datasets() -> List[str]:
    """Names of all registered datasets, sorted alphabetically."""
    return sorted(_REGISTRY)


def load_dataset(name: str, cfg: Config) -> EEGDataset:
    """Load a registered dataset by name and validate it."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown dataset '{name}'. Available: {available_datasets()}")
    data = _REGISTRY[name](cfg)
    data.validate()
    return data


# --------------------------------------------------------------------------- synthetic data
def _pink_noise(rng: np.random.Generator, shape: tuple, fs: float) -> np.ndarray:
    """1/f noise, a crude stand-in for background EEG."""
    n = shape[-1]
    spectrum = np.fft.rfft(rng.standard_normal(shape), axis=-1)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]  # avoid dividing by zero at DC
    # Scaling amplitudes by 1/sqrt(f) gives the noise an approximate 1/f power spectrum.
    spectrum /= np.sqrt(f)
    x = np.fft.irfft(spectrum, n=n, axis=-1)
    # Normalize the full generated array so amp_range, not noise scale, sets the SSVEP strength.
    return x / x.std()


def make_synthetic(
    name: str = "SYNTHETIC",
    n_subjects: int = 3,
    n_classes: int = 10,
    trials_per_class: int = 10,
    fs: int = 128,
    duration_s: float = 4.5,
    amp_range: tuple = (0.15, 0.30),
    seed: int = 0,
) -> EEGDataset:
    """Simulated SSVEP data for testing the pipeline without any download.

    Occipital channels carry the stimulus frequency (+ harmonics) at a high gain,
    other channels almost none, so decoders should score well above chance.
    """
    rng = np.random.default_rng(seed)
    ch_names = EPOC14 + ["Oz", "POz", "PO3", "PO4", "PO7", "PO8", "Pz", "Cz"]
    gain_map = {"Oz": 1.0, "O1": 0.9, "O2": 0.9, "POz": 0.8, "PO3": 0.7, "PO4": 0.7,
                "PO7": 0.6, "PO8": 0.6, "P7": 0.35, "P8": 0.35, "Pz": 0.3}
    # Assign strong simulated responses to posterior channels and weak responses elsewhere.
    gain = np.array([gain_map.get(c, 0.03) for c in ch_names])
    # Give every class an evenly spaced target frequency in the simulated range.
    freqs = np.linspace(8, 15.8, n_classes)
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples) / fs

    X, y, subject = [], [], []
    for s in range(1, n_subjects + 1):
        amp = rng.uniform(*amp_range)
        # SSVEP is phase-locked to stimulus onset, so each class keeps a fixed phase.
        class_phase = rng.uniform(0, 2 * np.pi, n_classes)
        for c, f in enumerate(freqs):
            for _ in range(trials_per_class):
                phase = class_phase[c] + rng.normal(0, 0.3)
                ssvep = sum((1.0 / h) * np.sin(2 * np.pi * h * f * t + h * phase) for h in (1, 2, 3))
                alpha = 0.6 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
                noise = _pink_noise(rng, (len(ch_names), n_samples), fs)
                X.append(gain[:, None] * amp * ssvep[None] + 0.5 * gain[:, None] * alpha[None] + noise)
                y.append(c)
                subject.append(s)
    return EEGDataset(name, np.array(X), np.array(y), np.array(subject), freqs, float(fs), ch_names)


@register_dataset("SYNTHETIC")
def _load_synthetic(cfg: Config) -> EEGDataset:
    """Loader for the default simulated dataset."""
    return make_synthetic("SYNTHETIC", cfg.n_subjects, fs=cfg.fs, seed=cfg.seed)


@register_dataset("SYNTHETIC_HARD")
def _load_synthetic_hard(cfg: Config) -> EEGDataset:
    """Same simulation with half the signal strength - handy to test that the
    recommendation really compares datasets of different difficulty."""
    return make_synthetic("SYNTHETIC_HARD", cfg.n_subjects, fs=cfg.fs, seed=cfg.seed + 1,
                          amp_range=(0.07, 0.15))


# --------------------------------------------------------------------------- public datasets (MOABB)
def _remaining_epoch_latency(epoch_start_s: float, requested_latency_s: float) -> float:
    """Return the additional crop needed to reach the requested onset delay."""
    return max(0.0, requested_latency_s - epoch_start_s)


def load_moabb(name: str, n_subjects: int, fs_target: int = 128,
               fmin: float = 3.0, fmax: float = 50.0,
               latency_s: float = 0.14) -> EEGDataset:
    """Download (first use) and epoch one of MOABB's SSVEP datasets.

    MOABB is imported here, not at the top of the file, so the rest of the
    project works even when it is not installed.
    """
    import moabb
    import moabb.datasets as moabb_datasets
    from moabb.paradigms import SSVEP

    moabb.set_log_level("ERROR")
    dataset = getattr(moabb_datasets, name)()
    subjects = dataset.subject_list[:n_subjects]
    paradigm = SSVEP(fmin=fmin, fmax=fmax, resample=fs_target, n_classes=None)
    epochs, labels, meta = paradigm.get_data(dataset=dataset, subjects=subjects, return_epochs=True)

    X = epochs.get_data()
    labels = np.asarray(labels).astype(str)

    # Keep only classes whose label is a stimulus frequency (drops e.g. "rest").
    freq_labels = []
    for label in np.unique(labels):
        try:
            float(label)
            freq_labels.append(label)
        except ValueError:
            logger.info("%s: dropping non-frequency class '%s'", name, label)
    # MOABB may include labels such as rest; only frequency-labelled trials enter the benchmark.
    mask = np.isin(labels, freq_labels)
    X, labels = X[mask], labels[mask]
    subject = np.asarray(meta["subject"])[mask]

    ordered = sorted(freq_labels, key=float)
    # Convert string-frequency labels into compact class IDs following ascending frequency.
    y = np.array([ordered.index(label) for label in labels])
    freqs = np.array([float(label) for label in ordered])
    fs = float(epochs.info["sfreq"])

    logger.info("%s: X=%s, %d classes, fs=%s Hz", name, X.shape, len(ordered), fs)
    logger.info("%s channels: %s", name, epochs.ch_names)
    # Account for the epoch's own start offset so custom latency settings work too.
    latency = _remaining_epoch_latency(float(dataset.interval[0]), latency_s)
    return EEGDataset(name, X, y, subject, freqs, fs, list(epochs.ch_names), latency_s=latency)


def _moabb_loader(moabb_name: str) -> Loader:
    """Build a registry loader for one MOABB dataset class."""

    def loader(cfg: Config) -> EEGDataset:
        """Download (if needed) and load the MOABB dataset with the run's settings."""
        return load_moabb(
            moabb_name, cfg.n_subjects, fs_target=cfg.fs, latency_s=cfg.latency_s
        )

    return loader


for _name in ("MAMEM3", "Nakanishi2015", "Wang2016", "Kalunga2016"):
    register_dataset(_name)(_moabb_loader(_name))


# --------------------------------------------------------------------------- your own recordings
def load_epoc_npz(name: str, path: str) -> EEGDataset:
    """Load our own recordings from an ``.npz`` file.

    Required arrays: ``X`` (trials, channels, samples), ``y`` (class index per
    trial, ordered by increasing frequency), ``freqs`` (Hz, as actually
    rendered by the monitor), ``fs``, ``ch_names``. Optional: ``subject``.
    """
    d = np.load(path, allow_pickle=True)
    subject = d["subject"] if "subject" in d else np.ones(len(d["y"]), dtype=int)
    return EEGDataset(name, d["X"], d["y"], subject, d["freqs"], float(d["fs"]), list(d["ch_names"]))


def register_npz_dataset(name: str, path: str) -> None:
    """Make an ``.npz`` file available as dataset ``name`` (one line to add data)."""

    def loader(cfg: Config) -> EEGDataset:
        """Load the registered ``.npz`` file (the config is not needed)."""
        return load_epoc_npz(name, path)

    _REGISTRY[name] = loader
