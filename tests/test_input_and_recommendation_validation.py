"""Regression tests for invalid settings and recommendation accounting."""
import numpy as np
import pandas as pd
import pytest

from imagen_it.config import Config
from imagen_it import datasets
from imagen_it.benchmark import run_benchmark
from imagen_it.datasets import EEGDataset, _remaining_epoch_latency
from imagen_it.recommend import recommend
from imagen_it.signal_utils import subset_classes
from run import _validate_args, build_parser


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--n-classes", "0"], "n-classes values must be positive"),
        (["--windows", "-1"], "windows must contain finite positive durations"),
        (["--cv-folds", "1"], "cv-folds must be at least 2"),
        (["--min-acc", "1.5"], "min-acc must be between 0 and 1"),
    ],
)
def test_cli_rejects_invalid_benchmark_settings(options, message):
    """Reject invalid numeric settings before the benchmark starts."""
    args = build_parser().parse_args(options)

    with pytest.raises(ValueError, match=message):
        _validate_args(args)


def test_subset_classes_rejects_zero_targets():
    """A zero-target request fails clearly instead of producing empty labels."""
    with pytest.raises(ValueError, match="must be positive"):
        subset_classes(np.asarray([0, 1]), np.asarray([8.0, 10.0]), 0)


def test_dataset_validation_rejects_float_labels():
    """Custom datasets must use integer labels accepted by the benchmark splitter."""
    data = EEGDataset(
        name="float-labels",
        X=np.ones((4, 4, 16)),
        y=np.asarray([0.0, 0.0, 1.0, 1.0]),
        subject=np.ones(4, dtype=int),
        freqs=np.asarray([8.0, 10.0]),
        fs=128.0,
        ch_names=["O1", "O2", "P7", "P8"],
    )

    with pytest.raises(ValueError, match="integer dtype"):
        data.validate()


def test_dataset_validation_rejects_multidimensional_labels():
    """Labels must be a one-dimensional class index for each trial."""
    data = EEGDataset(
        name="matrix-labels",
        X=np.ones((4, 4, 16)),
        y=np.asarray([[0, 0], [1, 1], [0, 0], [1, 1]]),
        subject=np.ones(4, dtype=int),
        freqs=np.asarray([8.0, 10.0]),
        fs=128.0,
        ch_names=["O1", "O2", "P7", "P8"],
    )

    with pytest.raises(ValueError, match="one-dimensional"):
        data.validate()


@pytest.mark.parametrize("present_class", [0, 1])
def test_benchmark_skips_subjects_missing_selected_target_classes(present_class):
    """Do not score a subject when selected targets are absent from its trials."""
    data = EEGDataset(
        name="missing-selected-targets",
        X=np.ones((6, 4, 512)),
        y=np.full(6, present_class, dtype=int),
        subject=np.ones(6, dtype=int),
        freqs=np.asarray([8.0, 10.0, 12.0]),
        fs=128.0,
        ch_names=["O1", "O2", "P7", "P8"],
    )
    cfg = Config(
        models=["CCA"],
        channel_sets={"EPOC_posterior_4": ["O1", "O2", "P7", "P8"]},
        epoc_channel_sets=["EPOC_posterior_4"],
        windows_s=[1.0],
        n_classes_list=[2],
        cv_folds=3,
    )

    assert run_benchmark(data, cfg).empty


def test_moabb_latency_uses_requested_delay_after_epoch_start():
    """Crop only the remaining latency when MOABB epochs start after onset."""
    assert _remaining_epoch_latency(0.15, 0.20) == pytest.approx(0.05)
    assert _remaining_epoch_latency(0.25, 0.20) == 0.0
    assert _remaining_epoch_latency(-0.5, 0.14) == pytest.approx(0.64)


def test_moabb_loader_passes_configured_latency(monkeypatch):
    """The registered MOABB loader forwards the run's onset-latency setting."""
    received = {}
    marker = object()

    def fake_load_moabb(name, n_subjects, fs_target=128, latency_s=0.14):
        """Capture the latency forwarded to the dataset loader."""
        received["latency_s"] = latency_s
        return marker

    monkeypatch.setattr(datasets, "load_moabb", fake_load_moabb)
    loaded = datasets._moabb_loader("MAMEM3")(Config(n_subjects=2, latency_s=0.23))

    assert loaded is marker
    assert received["latency_s"] == 0.23


def _recommendation_rows():
    """Return two models across two scenarios, with one failed model run."""
    return pd.DataFrame([
        dict(dataset="D", subject=1, model="A", channels="EPOC_posterior_4",
             window_s=1.0, n_classes=2, acc=0.9, itr=20.0, error=""),
        dict(dataset="D", subject=1, model="B", channels="EPOC_posterior_4",
             window_s=1.0, n_classes=2, acc=0.8, itr=15.0, error=""),
        dict(dataset="D", subject=1, model="A", channels="EPOC_posterior_4",
             window_s=2.0, n_classes=2, acc=np.nan, itr=np.nan, error="failed"),
        dict(dataset="D", subject=1, model="B", channels="EPOC_posterior_4",
             window_s=2.0, n_classes=2, acc=0.8, itr=15.0, error=""),
    ])


def test_recommendation_counts_failed_scenarios_as_unusable():
    """A failed scenario counts against the model's usable share."""
    cfg = Config(epoc_channel_sets=["EPOC_posterior_4"])

    ranking = recommend(_recommendation_rows(), cfg).model_ranking.set_index("model")

    assert ranking.loc["A", "usable_share"] == 0.5
    assert ranking.loc["B", "usable_share"] == 1.0


def test_recommendation_uses_only_eligible_channels_for_usable_share():
    """Non-EPOC channel results do not affect the recommendation usability share."""
    rows = pd.DataFrame([
        dict(dataset="D", subject=1, model="M", channels="EPOC_posterior_4",
             window_s=1.0, n_classes=2, acc=np.nan, itr=np.nan, error="failed"),
        dict(dataset="D", subject=1, model="N", channels="EPOC_posterior_4",
             window_s=1.0, n_classes=2, acc=0.9, itr=20.0, error=""),
        dict(dataset="D", subject=1, model="M", channels="EPOC_posterior_4",
             window_s=2.0, n_classes=2, acc=0.8, itr=15.0, error=""),
        dict(dataset="D", subject=1, model="N", channels="EPOC_posterior_4",
             window_s=2.0, n_classes=2, acc=0.8, itr=15.0, error=""),
        dict(dataset="D", subject=1, model="M", channels="Optimistic_8",
             window_s=1.0, n_classes=2, acc=0.95, itr=30.0, error=""),
        dict(dataset="D", subject=1, model="N", channels="Optimistic_8",
             window_s=1.0, n_classes=2, acc=0.8, itr=10.0, error=""),
    ])
    cfg = Config(epoc_channel_sets=["EPOC_posterior_4"])

    ranking = recommend(rows, cfg).model_ranking.set_index("model")

    assert ranking.loc["M", "usable_share"] == 0.5


def test_recommendation_falls_back_when_winner_lacks_reference_results():
    """A missing winner setting on the reference dataset falls back without crashing."""
    rows = [
        dict(dataset="A", subject=1, model="Alpha", channels="EPOC_posterior_4",
             window_s=1.0, n_classes=2, acc=0.95, itr=100.0, error=""),
        dict(dataset="A", subject=1, model="Beta", channels="EPOC_posterior_4",
             window_s=1.0, n_classes=2, acc=np.nan, itr=np.nan, error="failed"),
    ]
    for window in (2.0, 3.0, 4.0, 5.0):
        rows.extend([
            dict(dataset="B", subject=1, model="Alpha", channels="EPOC_posterior_4",
                 window_s=window, n_classes=2, acc=np.nan, itr=np.nan, error="failed"),
            dict(dataset="B", subject=1, model="Beta", channels="EPOC_posterior_4",
                 window_s=window, n_classes=2, acc=0.95, itr=200.0, error=""),
        ])
    cfg = Config(
        epoc_channel_sets=["EPOC_posterior_4"],
        dataset_weights={"A": 2.0, "B": 1.0},
    )

    recommendation = recommend(pd.DataFrame(rows), cfg)

    assert recommendation.best_model == "Beta"
    assert recommendation.reference_dataset == "A"
    assert recommendation.best_config["dataset"] == "B"
    assert "best available setting on B" in recommendation.summary()


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan")])
def test_recommendation_rejects_invalid_dataset_weights(weight):
    """Zero-total, negative, and non-finite active weights cannot produce a ranking."""
    cfg = Config(
        epoc_channel_sets=["EPOC_posterior_4"],
        dataset_weights={"D": weight},
    )

    with pytest.raises(ValueError, match="dataset weights|positive finite total weight"):
        recommend(_recommendation_rows(), cfg)
