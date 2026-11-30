"""Turn raw benchmark results into per-dataset tables and a Markdown report."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .formatted_report import write_excel, write_html
from .recommend import Recommendation

logger = logging.getLogger(__name__)


def _count_failures(errors: pd.Series) -> int:
    """Number of runs in ``errors`` where the model crashed (non-empty message)."""
    return int((errors.fillna("") != "").sum())


def per_dataset_table(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize one dataset: how every model performed in every setting.

    Subject results are averaged. ``acc_std`` shows the spread between
    subjects, ``n_failed`` counts runs where the model crashed.
    """
    # Combine subject-level rows so each report row summarizes one model/setting.
    grouped = results.groupby(["channels", "window_s", "n_classes", "model"])
    table = grouped.agg(
        acc=("acc", "mean"), acc_std=("acc", "std"), itr=("itr", "mean"),
        fit_s=("fit_s", "mean"), pred_ms=("pred_ms_per_trial", "mean"),
        n_subjects=("subject", "nunique"), n_ch=("n_ch", "min"),
        n_failed=("error", _count_failures),
    ).reset_index()
    table.insert(3, "chance", (1.0 / table["n_classes"]).round(3))
    # Best ITR first inside each setting, so the winner is always on top.
    return (table.sort_values(["channels", "window_s", "n_classes", "itr"],
                              ascending=[True, True, True, False])
                 .round(3).reset_index(drop=True))


def split_by_dataset(results: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """One summary table per dataset."""
    return {name: per_dataset_table(group) for name, group in results.groupby("dataset")}


def to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table (no extra dependency needed)."""
    def cell(v) -> str:
        """Format one table cell: floats trimmed to 3 decimals, NaN as '-'."""
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else f"{v:.3f}".rstrip("0").rstrip(".")
        return str(v)

    # Build the table directly so report generation does not require tabulate.
    header = "| " + " | ".join(df.columns) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def write_reports(results: pd.DataFrame, rec: Recommendation, out_dir: str) -> Dict[str, Path]:
    """Save raw results, one CSV per dataset, and the readable reports.

    Writes ``report.html`` (open in a browser), ``report.xlsx`` (Excel; needs
    openpyxl) and ``report.md``. Returns {"html": ..., "xlsx": ..., "md": ...}
    (the "xlsx" key is missing if openpyxl is not installed).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Keep the unaggregated results so users can inspect individual subjects and errors.
    results.to_csv(out / "results_raw.csv", index=False)

    lines = ["# imagen it - SSVEP benchmark report", "", "## Recommendation", "",
             "```", rec.summary(), "```", "",
             "### Model ranking (lower weighted_rank is better)", "", to_markdown(rec.model_ranking), "",
             "### Datasets (first row = reference dataset)", "", to_markdown(rec.dataset_summary), ""]

    tables = split_by_dataset(results)
    for name, table in tables.items():
        # Save a machine-readable summary beside the cross-dataset reports.
        table.to_csv(out / f"results_{name}.csv", index=False)
        lines += [f"## Dataset: {name}", "",
                  "Within each setting the best model (by ITR) is listed first.", "",
                  to_markdown(table), ""]

    report_path = out / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("wrote %s", report_path)

    paths = {"html": write_html(tables, rec, out / "report.html"), "md": report_path}
    xlsx = write_excel(tables, rec, out / "report.xlsx")
    if xlsx is not None:
        paths["xlsx"] = xlsx
    return paths
