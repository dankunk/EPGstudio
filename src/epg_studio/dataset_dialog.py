"""Resizable report of which recordings were matched with annotations, with export."""
from __future__ import annotations

import csv
import os
from datetime import datetime
from typing import List, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from . import theme
from .epg_io import DiscoveryReport

COLUMNS = ["Status", "Recording", "Hourly files", "Hours", "Folder", "Annotation file"]
STATUS_MATCHED = "Matched"
STATUS_NO_ANA = "No .ANA"
STATUS_NO_SIGNAL = "No recording"


def report_rows(rep: DiscoveryReport, fs: int = 100) -> List[Tuple[str, str, str, str, str, str]]:
    rows = []
    for r in rep.recordings:
        try:
            hours = sum(max(0, os.path.getsize(p) - 64) for p in r.signal_paths) / 4 / fs / 3600
            h_txt = f"{hours:.2f}"
        except OSError:
            h_txt = ""
        exts = ", ".join(os.path.splitext(p)[1] for p in r.signal_paths)
        rows.append((STATUS_MATCHED, r.name, f"{len(r.signal_paths)} ({exts})", h_txt,
                     os.path.dirname(r.signal_paths[0]), r.ana_path or ""))
    for p in rep.unmatched_signals:
        rows.append((STATUS_NO_ANA, os.path.splitext(os.path.basename(p))[0], os.path.basename(p), "",
                     os.path.dirname(p), ""))
    for p in rep.unmatched_anas:
        rows.append((STATUS_NO_SIGNAL, os.path.splitext(os.path.basename(p))[0], "", "", os.path.dirname(p), p))
    return rows


def write_csv(path: str, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


def write_markdown(path: str, rows, rep: DiscoveryReport, folders: List[str], recursive: bool) -> None:
    def esc(s: str) -> str:
        return str(s).replace("|", "\\|")

    n_m = sum(1 for r in rows if r[0] == STATUS_MATCHED)
    lines = [
        "# EPG Studio training data report", "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}", "",
        "Folders searched" + (" (including subfolders)" if recursive else "") + ":", "",
        *[f"- `{d}`" for d in folders], "",
        f"**{n_m} matched**, {len(rep.unmatched_signals)} recording(s) without an .ANA, "
        f"{len(rep.unmatched_anas)} .ANA file(s) without a recording, {rep.folders_scanned} folders scanned.", "",
        "Annotations are matched by file name, ignoring a trailing underscore (`rec_.ANA` pairs with `rec.D01`), "
        "next to the recording, in `<folder>_ANA`, in an `ANA` subfolder, or in `<ancestor>_ANA` up to two levels up.", "",
    ]
    for status, title in ((STATUS_MATCHED, "Matched"), (STATUS_NO_ANA, "Recordings without an .ANA (skipped)"),
                          (STATUS_NO_SIGNAL, ".ANA files without a recording")):
        sub = [r for r in rows if r[0] == status]
        if not sub:
            continue
        lines += [f"## {title} ({len(sub)})", "", "| " + " | ".join(COLUMNS[1:]) + " |",
                  "|" + "---|" * (len(COLUMNS) - 1)]
        lines += ["| " + " | ".join(esc(c) for c in r[1:]) + " |" for r in sub]
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


class DatasetReportDialog(QDialog):
    def __init__(self, parent, rep: DiscoveryReport, folders: List[str], recursive: bool, fs: int = 100):
        super().__init__(parent)
        self.setWindowTitle("Training data")
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1150, 620)
        self.rep, self.folders, self.recursive = rep, folders, recursive
        self.rows = report_rows(rep, fs)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(8)
        n_m = len(rep.recordings)
        head = QLabel(f"<b>{n_m} recordings matched</b> · {len(rep.unmatched_signals)} without an .ANA · "
                      f"{len(rep.unmatched_anas)} .ANA without a recording · {rep.folders_scanned} folders searched")
        lay.addWidget(head)
        note = QLabel("Annotations are matched by file name next to the recording, in a sibling <folder>_ANA folder, "
                      "in an ANA subfolder, or in an <ancestor>_ANA folder up to two levels above (e.g. 0zt_ANA for "
                      "recordings in 0zt/<session>/), ignoring a trailing underscore (rec_.ANA pairs with rec.D01). "
                      "Log and other non-numeric text files are not counted as recordings.")
        note.setWordWrap(True)
        theme.set_role(note, "muted")
        lay.addWidget(note)

        bar = QHBoxLayout()
        self.filter_status = QComboBox()
        self.filter_status.addItem("All", "")
        for s in (STATUS_MATCHED, STATUS_NO_ANA, STATUS_NO_SIGNAL):
            self.filter_status.addItem(s, s)
        self.filter_status.currentIndexChanged.connect(self._apply_filter)
        self.filter_text = QLineEdit()
        self.filter_text.setPlaceholderText("Filter by name or folder…")
        self.filter_text.textChanged.connect(self._apply_filter)
        bar.addWidget(QLabel("Show"))
        bar.addWidget(self.filter_status)
        bar.addWidget(self.filter_text, 1)
        lay.addLayout(bar)

        self.table = QTableWidget(len(self.rows), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideLeft)
        colors = {STATUS_MATCHED: theme.SUCCESS, STATUS_NO_ANA: theme.WARNING, STATUS_NO_SIGNAL: theme.WARNING}
        for i, row in enumerate(self.rows):
            for j, val in enumerate(row):
                it = QTableWidgetItem(os.path.basename(val) if (j == 5 and val) else val)
                it.setToolTip(val)
                if j == 0:
                    it.setForeground(QBrush(QColor(colors[val])))
                if j == 3:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, it)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        self.table.resizeColumnsToContents()
        for j, cap in ((1, 260), (4, 460)):
            self.table.setColumnWidth(j, min(self.table.columnWidth(j), cap))
        self.table.setSortingEnabled(True)
        lay.addWidget(self.table, 1)

        btns = QHBoxLayout()
        b_copy = QPushButton("Copy selected rows")
        b_copy.clicked.connect(self._copy)
        b_md = QPushButton("Export Markdown…")
        b_md.setToolTip("Readable report grouped by status (opens in any text editor or renders on GitHub)")
        b_md.clicked.connect(lambda: self._export("md"))
        b_csv = QPushButton("Export CSV…")
        b_csv.setToolTip("One row per file, for Excel or R")
        b_csv.clicked.connect(lambda: self._export("csv"))
        b_close = QPushButton("Close")
        b_close.clicked.connect(self.accept)
        btns.addWidget(b_copy)
        btns.addStretch(1)
        btns.addWidget(b_md)
        btns.addWidget(b_csv)
        btns.addWidget(b_close)
        lay.addLayout(btns)

    def _apply_filter(self):
        status = self.filter_status.currentData()
        text = self.filter_text.text().strip().lower()
        for r in range(self.table.rowCount()):
            vals = [self.table.item(r, c).toolTip() or self.table.item(r, c).text() for c in range(len(COLUMNS))]
            show = (not status or vals[0] == status) and (not text or any(text in v.lower() for v in vals[1:]))
            self.table.setRowHidden(r, not show)

    def _copy(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            rows = [r for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)]
        text = "\n".join("\t".join(self.table.item(r, c).toolTip() for c in range(len(COLUMNS))) for r in rows)
        QGuiApplication.clipboard().setText("\t".join(COLUMNS) + "\n" + text)

    def _export(self, kind: str):
        default_dir = self.folders[0] if self.folders else os.getcwd()
        stamp = datetime.now().strftime("%Y%m%d")
        if kind == "md":
            path, _ = QFileDialog.getSaveFileName(self, "Export report", os.path.join(default_dir, f"epg_training_data_{stamp}.md"),
                                                  "Markdown (*.md);;Text (*.txt)")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export table", os.path.join(default_dir, f"epg_training_data_{stamp}.csv"),
                                                  "CSV (*.csv)")
        if not path:
            return
        try:
            if kind == "md":
                write_markdown(path, self.rows, self.rep, self.folders, self.recursive)
            else:
                write_csv(path, self.rows)
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QMessageBox.information(self, "Exported", f"Saved {os.path.basename(path)}")
