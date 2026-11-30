"""Easy-to-read report formats: a styled HTML page and a formatted Excel workbook.

Both show, for every dataset and every (channel set, number of targets) setting,
one compact table: models as rows, window lengths as columns, accuracy coloured
from red (at or below chance) to green (high), and the best model per window
marked. The full numbers stay available in the CSV files.
"""
from __future__ import annotations

import html
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .recommend import Recommendation

try:  # Excel output is optional: everything else works without openpyxl
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError:  # pragma: no cover - depends on the environment
    Workbook = None

logger = logging.getLogger(__name__)

_GREEN = (102, 187, 106)   # colour of a perfect accuracy cell
_BELOW_CHANCE = "#f8d7da"  # light red
_MISSING = "#e0e0e0"       # grey: the model failed here

# One setting = (title, chance level, window lengths, table of models x (metric, window)).
SettingTable = Tuple[str, float, List[float], pd.DataFrame]


# --------------------------------------------------------------------------- shared helpers
def _acc_color(acc: float, chance: float) -> str:
    """Background colour (#rrggbb) for an accuracy cell.

    Red at or below chance, grey if missing, otherwise white fading to green as
    accuracy goes from chance to 100%.
    """
    if acc is None or np.isnan(acc):
        return _MISSING
    if acc <= chance:
        return _BELOW_CHANCE
    # Scale the remaining accuracy range into a white-to-green color ramp.
    t = min(1.0, (acc - chance) / (1.0 - chance))
    r, g, b = (round(255 - t * (255 - c)) for c in _GREEN)
    return f"#{r:02x}{g:02x}{b:02x}"


def _fmt_acc(acc: float) -> str:
    """Accuracy as a whole-number percentage, or 'failed' if the model crashed."""
    return "failed" if np.isnan(acc) else f"{acc:.0%}"


def _fmt_itr(itr: float) -> str:
    """ITR with one decimal, or '-' when missing."""
    return "-" if np.isnan(itr) else f"{itr:.1f}"


def _setting_tables(table: pd.DataFrame) -> List[SettingTable]:
    """Split one dataset's summary table into readable per-setting tables.

    One table per (channel set, number of targets); rows are models (best ITR
    first), columns are accuracy and ITR for each window length.
    """
    out: List[SettingTable] = []
    for (channels, n_classes), group in table.groupby(["channels", "n_classes"], sort=False):
        # Pivot each setting so models become rows and each window has acc/ITR columns.
        wide = group.set_index(["model", "window_s"])[["acc", "itr"]].unstack("window_s")
        windows = sorted(wide["acc"].columns)
        # Put accuracy and ITR side by side for each window in display order.
        wide = wide[[(metric, w) for w in windows for metric in ("acc", "itr")]]
        best_first = wide["itr"].max(axis=1).sort_values(ascending=False, na_position="last").index
        chance = float(group["chance"].iloc[0])
        n_ch = int(group["n_ch"].iloc[0])
        title = f"{channels} - {n_classes} targets (chance {chance:.0%}), {n_ch} channels used"
        out.append((title, chance, windows, wide.loc[best_first]))
    return out


def _best_models(pivot: pd.DataFrame, windows: List[float]) -> Dict[float, str]:
    """For each window, the model with the highest ITR (skipped if nobody beats chance)."""
    best = {}
    for w in windows:
        col = pivot[("itr", w)]
        # Zero ITR means no above-chance information, so don't mark a winner there.
        if col.notna().any() and col.max() > 0:
            best[w] = str(col.idxmax())
    return best


# --------------------------------------------------------------------------- HTML
_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1000px;color:#222;padding:0 12px}
h1{margin-bottom:0} h2{margin-top:40px;border-bottom:2px solid #ddd;padding-bottom:4px}
h3{margin:24px 0 6px;font-size:1.05em} .sub{color:#666;margin-top:4px}
.rec{background:#eef7ee;border-left:5px solid #4caf50;padding:12px 16px;margin:16px 0;white-space:pre-line}
.legend{color:#555;font-size:.9em;margin:8px 0 0}
.scroll{overflow-x:auto} table{border-collapse:collapse;margin:4px 0 8px}
th,td{border:1px solid #ccc;padding:5px 12px;text-align:center}
th{background:#f0f0f0} td.model{text-align:left;font-weight:600}
td.best{font-weight:700;outline:2px solid #1b5e20;outline-offset:-2px;color:#1b5e20}
table.plain td{text-align:left} table.plain tr:first-child td{font-weight:600}
"""


def _html_dataframe(df: pd.DataFrame) -> str:
    """A simple HTML table for a summary DataFrame (floats shown with 3 decimals)."""
    def cell(v) -> str:
        """Format one value as an HTML-safe string."""
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else f"{v:.3f}".rstrip("0").rstrip(".")
        # Escape labels and text so report values are displayed, not interpreted as markup.
        return html.escape(str(v))

    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f"<div class='scroll'><table class='plain'><tr>{head}</tr>{body}</table></div>"


def _html_setting(title: str, chance: float, windows: List[float], pivot: pd.DataFrame) -> str:
    """HTML for one setting table (see :func:`_setting_tables`)."""
    best = _best_models(pivot, windows)
    head1 = "<th rowspan='2'>Model</th>" + "".join(
        f"<th colspan='2'>{w:g} s window</th>" for w in windows)
    head2 = "".join("<th>Accuracy</th><th>ITR (bits/min)</th>" for _ in windows)
    rows = []
    for model, r in pivot.iterrows():
        cells = [f"<td class='model'>{html.escape(str(model))}</td>"]
        for w in windows:
            acc, itr = r[("acc", w)], r[("itr", w)]
            css = " class='best'" if best.get(w) == model else ""
            cells.append(f"<td style='background:{_acc_color(acc, chance)}'>{_fmt_acc(acc)}</td>"
                         f"<td{css}>{_fmt_itr(itr)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f"<h3>{html.escape(title)}</h3><div class='scroll'><table>"
            f"<tr>{head1}</tr><tr>{head2}</tr>{''.join(rows)}</table></div>")


def write_html(tables: Dict[str, pd.DataFrame], rec: Recommendation, path: Path) -> Path:
    """Write the styled HTML report and return its path.

    ``tables`` maps dataset name -> per-dataset summary table.
    """
    parts = [
        "<h1>imagen it - SSVEP benchmark</h1>",
        f"<p class='sub'>Generated {datetime.now():%Y-%m-%d %H:%M}</p>",
        f"<div class='rec'>{html.escape(rec.summary())}</div>",
        "<h2>Model ranking</h2><p class='sub'>Lower weighted_rank is better.</p>",
        _html_dataframe(rec.model_ranking),
        "<h2>Datasets</h2><p class='sub'>First row = reference dataset (most EPOC-like).</p>",
        _html_dataframe(rec.dataset_summary),
    ]
    for name, table in tables.items():
        parts.append(f"<h2>Dataset: {html.escape(name)}</h2>")
        parts.append("<p class='legend'>Accuracy colour: red = at or below chance, darker green = "
                     "higher. Bold outlined ITR = best model for that window. "
                     "ITR includes the gaze-shift time.</p>")
        parts += [_html_setting(*setting) for setting in _setting_tables(table)]

    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>SSVEP benchmark</title>"
            f"<style>{_CSS}</style></head><body>{''.join(parts)}</body></html>")
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    logger.info("wrote %s", path)
    return path


# --------------------------------------------------------------------------- Excel
def _sheet_name(name: str, existing: List[str]) -> str:
    """Excel-safe, unique sheet name (max 31 characters, no special characters)."""
    # Excel disallows these characters and limits worksheet names to 31 characters.
    base = re.sub(r"[\\/*?:\[\]]", "_", name)[:31]
    candidate, n = base, 2
    # Add a numeric suffix if sanitizing/truncating caused a name collision.
    while candidate in existing:
        candidate = f"{base[:28]}_{n}"
        n += 1
    return candidate


def _xl_dataframe(ws, title: str, df: pd.DataFrame, row: int) -> int:
    """Write a titled DataFrame starting at ``row``; return the next free row."""
    ws.cell(row, 1, title).font = Font(bold=True, size=12)
    row += 1
    for j, col in enumerate(df.columns, start=1):
        cell = ws.cell(row, j, str(col))
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="F0F0F0")
    for values in df.itertuples(index=False):
        row += 1
        for j, v in enumerate(values, start=1):
            # Convert NumPy scalars to native Python values supported by openpyxl.
            ws.cell(row, j, None if (isinstance(v, float) and np.isnan(v)) else
                    (float(v) if isinstance(v, np.floating) else
                     (int(v) if isinstance(v, np.integer) else v)))
    return row + 2


def _xl_setting(ws, setting: SettingTable, row: int) -> int:
    """Write one setting table starting at ``row``; return the next free row."""
    title, chance, windows, pivot = setting
    header_fill = PatternFill("solid", fgColor="F0F0F0")
    centered = Alignment(horizontal="center")
    ws.cell(row, 1, title).font = Font(bold=True, size=12)
    row += 1

    # Two header rows: window labels on top, metric names below.
    ws.cell(row, 1, "Model")
    ws.merge_cells(start_row=row, start_column=1, end_row=row + 1, end_column=1)
    for i, w in enumerate(windows):
        ws.cell(row, 2 + 2 * i, f"{w:g} s window")
        ws.merge_cells(start_row=row, start_column=2 + 2 * i, end_row=row, end_column=3 + 2 * i)
        ws.cell(row + 1, 2 + 2 * i, "Accuracy")
        ws.cell(row + 1, 3 + 2 * i, "ITR (bits/min)")
    for r in (row, row + 1):
        for c in range(1, 2 + 2 * len(windows)):
            ws.cell(r, c).font = Font(bold=True)
            ws.cell(r, c).fill = header_fill
            ws.cell(r, c).alignment = centered
    row += 2

    best = _best_models(pivot, windows)
    for model, values in pivot.iterrows():
        ws.cell(row, 1, str(model)).font = Font(bold=True)
        for i, w in enumerate(windows):
            acc, itr = values[("acc", w)], values[("itr", w)]
            acc_cell = ws.cell(row, 2 + 2 * i, "failed" if np.isnan(acc) else float(acc))
            acc_cell.number_format = "0%"
            acc_cell.alignment = centered
            acc_cell.fill = PatternFill("solid", fgColor=_acc_color(acc, chance)[1:])
            itr_cell = ws.cell(row, 3 + 2 * i, None if np.isnan(itr) else float(itr))
            itr_cell.number_format = "0.0"
            itr_cell.alignment = centered
            if best.get(w) == model:  # best model for this window
                itr_cell.font = Font(bold=True, color="1B5E20")
        row += 1
    return row + 1


def _xl_widths(ws, first: int = 18, other: int = 14, n_cols: int = 12) -> None:
    """Set readable column widths on a worksheet."""
    ws.column_dimensions["A"].width = first
    for j in range(2, n_cols + 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = other


def write_excel(tables: Dict[str, pd.DataFrame], rec: Recommendation, path: Path) -> Optional[Path]:
    """Write the formatted Excel workbook (a Summary sheet + one sheet per dataset).

    Returns the path, or None if openpyxl is not installed.
    """
    if Workbook is None:
        logger.warning("openpyxl not installed: skipping the Excel report (pip install openpyxl)")
        return None
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "imagen it - SSVEP benchmark"
    ws["A1"].font = Font(bold=True, size=14)
    row = 3
    for line in rec.summary().split("\n"):
        ws.cell(row, 1, line)
        row += 1
    row = _xl_dataframe(ws, "Model ranking (lower weighted_rank is better)", rec.model_ranking, row + 1)
    _xl_dataframe(ws, "Datasets (first row = reference dataset)", rec.dataset_summary, row)
    _xl_widths(ws, first=18, other=20, n_cols=8)

    for name, table in tables.items():
        sheet = wb.create_sheet(_sheet_name(name, wb.sheetnames))
        row = 1
        for setting in _setting_tables(table):
            row = _xl_setting(sheet, setting, row)
        _xl_widths(sheet)

    path = Path(path)
    wb.save(path)
    logger.info("wrote %s", path)
    return path
