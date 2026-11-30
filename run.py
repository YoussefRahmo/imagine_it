"""Command-line entry point.

Examples
--------
Dry run on simulated data (no downloads)::

    python run.py

First real run (downloads MAMEM3)::

    python run.py --datasets MAMEM3 --n-subjects 3 --windows 1 2

Add our own EPOC recordings as a dataset::

    python run.py --datasets MAMEM3 OurEPOC --npz OurEPOC=data/our_epoc.npz

Re-run only the recommendation from saved results::

    python run.py --recommend-only results/results_raw.csv
"""
from __future__ import annotations

import argparse
import logging
import math
import webbrowser
from typing import Dict, List, Optional

import pandas as pd

from imagen_it.benchmark import run_all
from imagen_it.config import ALL_MODELS, Config, torch_available
from imagen_it.datasets import available_datasets, register_npz_dataset
from imagen_it.recommend import recommend
from imagen_it.report import write_reports


def _parse_pairs(items: Optional[List[str]], what: str) -> Dict[str, str]:
    """Turn ['A=1', 'B=2'] into {'A': '1', 'B': '2'}."""
    pairs = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--{what} expects NAME=VALUE, got '{item}'")
        # Split once so values such as file paths may themselves contain '='.
        key, value = item.split("=", 1)
        pairs[key] = value
    return pairs


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options."""
    p = argparse.ArgumentParser(description="imagen it - SSVEP decoder benchmark",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--datasets", nargs="+", default=["SYNTHETIC"], help="dataset names to run")
    p.add_argument("--models", nargs="+", default=None, choices=ALL_MODELS,
                   help="models to run (default: all; EEGNet only if PyTorch is installed)")
    p.add_argument("--n-subjects", type=int, default=3)
    p.add_argument("--windows", nargs="+", type=float, default=[1.0, 2.0, 3.0], help="window lengths in seconds")
    p.add_argument("--n-classes", nargs="+", type=int, default=None,
                   help="numbers of targets to test, e.g. 5 10 20 40 (default: all in the dataset)")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--eegnet-epochs", type=int, default=60)
    p.add_argument("--min-acc", type=float, default=0.70, help="accuracy below this counts as unusable")
    p.add_argument("--npz", nargs="+", metavar="NAME=PATH", help="register our own .npz datasets")
    p.add_argument("--weight", nargs="+", metavar="NAME=W", help="override dataset weights for the recommendation")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--open", action="store_true", help="open the HTML report in the browser when done")
    p.add_argument("--recommend-only", metavar="CSV", help="skip the benchmark, use a saved results_raw.csv")
    return p


def _validate_args(args: argparse.Namespace) -> None:
    """Reject invalid benchmark settings before loading data or training models."""
    if args.n_subjects < 1:
        raise ValueError("--n-subjects must be at least 1")
    if not args.windows or any(not math.isfinite(window) or window <= 0 for window in args.windows):
        raise ValueError("--windows must contain finite positive durations")
    if args.n_classes is not None and any(count < 1 for count in args.n_classes):
        raise ValueError("--n-classes values must be positive")
    if args.n_classes is not None and len(set(args.n_classes)) != len(args.n_classes):
        raise ValueError("--n-classes values must be unique")
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2")
    if args.eegnet_epochs < 1:
        raise ValueError("--eegnet-epochs must be at least 1")
    if not math.isfinite(args.min_acc) or not 0 <= args.min_acc <= 1:
        raise ValueError("--min-acc must be between 0 and 1")


def main() -> None:
    """Parse options, run the benchmark (or load saved results), recommend and write reports."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Register custom datasets before checking that every requested name is known.
    for name, path in _parse_pairs(args.npz, "npz").items():
        register_npz_dataset(name, path)

    # Build the run configuration from CLI options, then apply optional overrides.
    cfg = Config(datasets=args.datasets, n_subjects=args.n_subjects, windows_s=args.windows,
                 cv_folds=args.cv_folds, eegnet_epochs=args.eegnet_epochs,
                 min_acc=args.min_acc, out_dir=args.out_dir)
    if args.models:
        cfg.models = args.models
    elif not torch_available():
        logging.warning("PyTorch not installed: EEGNet is skipped (pip install torch to enable it)")
    if args.n_classes:
        cfg.n_classes_list = args.n_classes
    cfg.dataset_weights.update({k: float(v) for k, v in _parse_pairs(args.weight, "weight").items()})

    unknown = [d for d in cfg.datasets if d not in available_datasets()]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}. Available: {available_datasets()}")

    # Reuse saved measurements when requested; otherwise load data and run the benchmark.
    results = pd.read_csv(args.recommend_only) if args.recommend_only else run_all(cfg)
    rec = recommend(results, cfg)
    # Generate all report formats from the same results and recommendation.
    paths = write_reports(results, rec, cfg.out_dir)

    print("\n" + rec.summary())
    print("\nModel ranking:\n" + rec.model_ranking.to_string(index=False))
    print(f"\nReadable report (open in a browser): {paths['html']}")
    if "xlsx" in paths:
        print(f"Excel report: {paths['xlsx']}")
    print(f"Plain-text tables: {paths['md']}")
    if args.open:
        webbrowser.open(paths["html"].resolve().as_uri())


if __name__ == "__main__":
    main()
