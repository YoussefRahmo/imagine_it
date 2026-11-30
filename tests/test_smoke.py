"""Quick tests. Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from imagen_it.benchmark import run_benchmark
from imagen_it.config import Config, default_models
from imagen_it.datasets import load_dataset, make_synthetic, register_npz_dataset
from imagen_it.metrics import itr_bits_per_min
from imagen_it.models import MODEL_BUILDERS
from imagen_it.recommend import recommend


def small_cfg(**kw) -> Config:
    """A fast config: one subject, one window, one channel set, four cheap models."""
    base = dict(n_subjects=1, windows_s=[2.0], cv_folds=3,
                models=["CCA", "FBCCA", "TRCA", "FBTRCA"],
                channel_sets={"EPOC_all_14": Config().channel_sets["EPOC_all_14"]},
                epoc_channel_sets=["EPOC_all_14"])
    base.update(kw)
    return Config(**base)


def test_itr_is_zero_at_chance_and_grows_with_accuracy():
    """ITR is 0 at chance level and increases with accuracy."""
    assert itr_bits_per_min(0.1, 10, 2.0) == 0.0
    assert itr_bits_per_min(0.9, 10, 2.0) > itr_bits_per_min(0.5, 10, 2.0) > 0


def test_synthetic_pipeline_beats_chance():
    """The classical models run without errors and CCA is well above chance (0.1)."""
    cfg = small_cfg()
    res = run_benchmark(load_dataset("SYNTHETIC", cfg), cfg)
    assert set(res["model"]) == set(cfg.models)
    assert (res["error"] == "").all()
    assert res.loc[res.model == "CCA", "acc"].mean() > 0.5


def test_csp_lda_runs_and_beats_chance():
    """CSP+LDA trains, predicts and is clearly above chance on simulated data."""
    cfg = small_cfg(models=["CSP_LDA"])
    res = run_benchmark(load_dataset("SYNTHETIC", cfg), cfg)
    assert (res["error"] == "").all()
    assert res["acc"].mean() > 0.3  # chance is 0.1


def test_eegnet_runs_when_torch_is_installed():
    """EEGNet trains and predicts (skipped automatically if PyTorch is missing)."""
    pytest.importorskip("torch")
    cfg = small_cfg(models=["EEGNet"], eegnet_epochs=3)
    res = run_benchmark(load_dataset("SYNTHETIC", cfg), cfg)
    assert (res["error"] == "").all()
    assert res["acc"].notna().all()


def test_every_default_model_has_a_builder():
    """Each name in the default model list can be built (CSP_LDA and EEGNet included in ALL_MODELS)."""
    assert set(default_models()) <= set(MODEL_BUILDERS)
    assert {"CSP_LDA", "EEGNet"} <= set(MODEL_BUILDERS)


def test_recommend_prefers_the_better_model():
    """The model with higher accuracy wins, and the higher-weight dataset is the reference."""
    rows = []
    for ds in ("A", "B"):
        for model, acc in (("good", 0.95), ("bad", 0.40)):
            rows.append(dict(dataset=ds, subject=1, model=model, channels="EPOC_all_14",
                             window_s=2.0, n_classes=10, acc=acc,
                             itr=itr_bits_per_min(acc, 10, 2.5), error=""))
    cfg = small_cfg(dataset_weights={"A": 2.0})
    rec = recommend(pd.DataFrame(rows), cfg)
    assert rec.best_model == "good"
    assert rec.reference_dataset == "A"


def test_own_npz_dataset_can_be_added(tmp_path):
    """A user's .npz recording can be registered and loaded like any other dataset."""
    d = make_synthetic(n_subjects=1, trials_per_class=5)
    path = tmp_path / "mine.npz"
    np.savez(path, X=d.X, y=d.y, freqs=d.freqs, fs=d.fs, ch_names=d.ch_names, subject=d.subject)
    register_npz_dataset("Mine", str(path))
    assert load_dataset("Mine", Config()).X.shape == d.X.shape


def test_formatted_reports_are_written(tmp_path):
    """write_reports produces the HTML (and Excel, if openpyxl exists) with models and a recommendation."""
    from imagen_it.report import write_reports

    cfg = small_cfg(windows_s=[1.0, 2.0])
    res = run_benchmark(load_dataset("SYNTHETIC", cfg), cfg)
    paths = write_reports(res, recommend(res, cfg), str(tmp_path))
    page = paths["html"].read_text(encoding="utf-8")
    assert "Recommended model" in page and "FBCCA" in page and "1 s window" in page
    if "xlsx" in paths:
        openpyxl = pytest.importorskip("openpyxl")
        wb = openpyxl.load_workbook(paths["xlsx"])
        assert wb.sheetnames == ["Summary", "SYNTHETIC"]
