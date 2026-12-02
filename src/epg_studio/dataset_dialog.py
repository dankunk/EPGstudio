"""Resizable report of which recordings were matched with annotations, with in-memory filtering and export."""
from __future__ import annotations

import csv
import os
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Set, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import theme
from .epg_io import DiscoveryReport, Recording
from .ui_controllers import get_dataset_group, make_dataset_filter

COLUMNS = ["Status", "Recording", "Hourly files", "Hours", "Folder", "Annotation file"]
TABLE_COLUMNS = ["Include", "Status", "Dataset", "Recording", "Hourly files", "Hours", "Folder", "Annotation file"]
STATUS_MATCHED = "Matched"
STATUS_NO_ANA = "No .ANA"
STATUS_NO_SIGNAL = "No recording"


def report_rows(rep: DiscoveryReport, fs: float = 100.0) -> List[Tuple[str, str, str, str, str, str]]:
    rows = []
    for r in rep.recordings:
        try:
            r_fs = getattr(r, "fs", fs) or fs
            hours = sum(max(0, os.path.getsize(p) - 64) for p in r.signal_paths) / 4 / r_fs / 3600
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


def _table_entries(rep: DiscoveryReport, fs: float = 100.0) -> List[dict]:
    entries: List[dict] = []
    for r in rep.recordings:
        try:
            r_fs = getattr(r, "fs", fs) or fs
            hours = sum(max(0, os.path.getsize(p) - 64) for p in r.signal_paths) / 4 / r_fs / 3600
            h_txt = f"{hours:.2f}"
        except OSError:
            h_txt = ""
        exts = ", ".join(os.path.splitext(p)[1] for p in r.signal_paths)
        ds = get_dataset_group(r)
        raw_ds = get_dataset_group(r, combine_dk=False)
        entries.append({
            "status": STATUS_MATCHED,
            "dataset": ds,
            "raw_dataset": raw_ds,
            "name": r.name,
            "uid": getattr(r, "uid", "") or "",
            "files": f"{len(r.signal_paths)} ({exts})",
            "hours": h_txt,
            "folder": os.path.dirname(r.signal_paths[0]),
            "ana": r.ana_path or "",
        })
    for p in rep.unmatched_signals:
        ds = os.path.basename(os.path.dirname(p)) or "default"
        entries.append({
            "status": STATUS_NO_ANA,
            "dataset": ds,
            "raw_dataset": ds,
            "name": os.path.splitext(os.path.basename(p))[0],
            "uid": "",
            "files": os.path.basename(p),
            "hours": "",
            "folder": os.path.dirname(p),
            "ana": "",
        })
    for p in rep.unmatched_anas:
        ds = os.path.basename(os.path.dirname(p)) or "default"
        entries.append({
            "status": STATUS_NO_SIGNAL,
            "dataset": ds,
            "raw_dataset": ds,
            "name": os.path.splitext(os.path.basename(p))[0],
            "uid": "",
            "files": "",
            "hours": "",
            "folder": os.path.dirname(p),
            "ana": p,
        })
    return entries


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


def _norm_uid(uid: object) -> str:
    s = str(uid or "")
    return os.path.normcase(s) if s else ""


class DatasetReportDialog(QDialog):
    def __init__(
        self,
        parent,
        rep: DiscoveryReport,
        folders: List[str],
        recursive: bool,
        fs: float = 100.0,
        *,
        excluded_datasets: Optional[Iterable[str]] = None,
        excluded_names: Optional[Iterable[str]] = None,
        excluded_uids: Optional[Iterable[str]] = None,
        selection_mode: bool = True,
    ):
        super().__init__(parent)
        self.setWindowTitle("Training & evaluation data (in-memory subset)")
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1200, 660)
        self.rep, self.folders, self.recursive = rep, folders, recursive
        self.selection_mode = selection_mode
        self.rows = report_rows(rep, fs)
        self._entries = _table_entries(rep, fs)
        self._excluded_datasets: Set[str] = {str(x).strip() for x in (excluded_datasets or ()) if str(x).strip()}
        self._excluded_names: Set[str] = {str(x).strip() for x in (excluded_names or ()) if str(x).strip()}
        self._excluded_uids: Set[str] = {str(x) for x in (excluded_uids or ()) if str(x)}
        self._updating_checks = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(8)
        n_m = len(rep.recordings)
        head = QLabel(
            f"<b>{n_m} recordings matched</b> · {len(rep.unmatched_signals)} without an .ANA · "
            f"{len(rep.unmatched_anas)} .ANA without a recording · {rep.folders_scanned} folders searched"
        )
        lay.addWidget(head)
        note = QLabel(
            "Dataset/recording selection is strictly in-memory for training and evaluation (files on disk are never "
            "modified). Annotations are matched by file name next to the recording, in <folder>_ANA, in an ANA "
            "subfolder, or in <ancestor>_ANA up to two levels above."
        )
        note.setWordWrap(True)
        theme.set_role(note, "muted")
        lay.addWidget(note)

        # Dataset-group toggles
        matched_datasets = sorted({e["dataset"] for e in self._entries if e["status"] == STATUS_MATCHED})
        self.dataset_checks: Dict[str, QCheckBox] = {}
        if matched_datasets:
            ds_box = QGroupBox("Datasets (in-memory include / exclude)")
            ds_lay = QHBoxLayout(ds_box)
            ds_lay.setContentsMargins(8, 6, 8, 6)
            ds_lay.setSpacing(12)
            for ds in matched_datasets:
                cb = QCheckBox(ds)
                cb.setChecked(self._is_dataset_group_checked(ds))
                cb.toggled.connect(lambda checked, d=ds: self._on_dataset_toggled(d, checked))
                self.dataset_checks[ds] = cb
                ds_lay.addWidget(cb)
            ds_lay.addStretch(1)
            lay.addWidget(ds_box)

        bar = QHBoxLayout()
        self.filter_status = QComboBox()
        self.filter_status.addItem("All", "")
        for s in (STATUS_MATCHED, STATUS_NO_ANA, STATUS_NO_SIGNAL):
            self.filter_status.addItem(s, s)
        self.filter_status.currentIndexChanged.connect(self._apply_filter)
        self.filter_text = QLineEdit()
        self.filter_text.setPlaceholderText("Filter by dataset, name or folder…")
        self.filter_text.textChanged.connect(self._apply_filter)
        bar.addWidget(QLabel("Show"))
        bar.addWidget(self.filter_status)
        bar.addWidget(self.filter_text, 1)

        self.btn_include_all = QPushButton("Include all")
        self.btn_include_all.clicked.connect(self.include_all)
        self.btn_exclude_visible = QPushButton("Exclude visible")
        self.btn_exclude_visible.clicked.connect(self.exclude_visible)
        self.btn_include_only_visible = QPushButton("Include only visible")
        self.btn_include_only_visible.clicked.connect(self.include_only_visible)
        bar.addWidget(self.btn_include_all)
        bar.addWidget(self.btn_exclude_visible)
        bar.addWidget(self.btn_include_only_visible)
        lay.addLayout(bar)

        self.table = QTableWidget(len(self._entries), len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideLeft)
        colors = {STATUS_MATCHED: theme.SUCCESS, STATUS_NO_ANA: theme.WARNING, STATUS_NO_SIGNAL: theme.WARNING}

        self._updating_checks = True
        try:
            for i, entry in enumerate(self._entries):
                is_matched = entry["status"] == STATUS_MATCHED
                included = self._is_entry_included(entry)
                meta = {
                    "status": entry["status"],
                    "dataset": entry["dataset"],
                    "raw_dataset": entry.get("raw_dataset", entry["dataset"]),
                    "name": entry["name"],
                    "uid": entry["uid"],
                }
                vals = [
                    "",
                    entry["status"],
                    entry["dataset"],
                    entry["name"],
                    entry["files"],
                    entry["hours"],
                    entry["folder"],
                    entry["ana"],
                ]
                for j, val in enumerate(vals):
                    text = os.path.basename(val) if (j == 7 and val) else val
                    it = QTableWidgetItem(text)
                    it.setToolTip(val)
                    if j == 0:
                        it.setData(Qt.ItemDataRole.UserRole, meta)
                        if is_matched:
                            it.setFlags(
                                Qt.ItemFlag.ItemIsEnabled
                                | Qt.ItemFlag.ItemIsSelectable
                                | Qt.ItemFlag.ItemIsUserCheckable
                            )
                            it.setCheckState(Qt.CheckState.Checked if included else Qt.CheckState.Unchecked)
                            it.setToolTip("Checked = included in memory for training / evaluation")
                        else:
                            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                            it.setToolTip("Unmatched files are not used for training")
                    if j == 1:
                        it.setForeground(QBrush(QColor(colors[val])))
                    if j == 5:
                        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(i, j, it)
        finally:
            self._updating_checks = False

        self.table.itemChanged.connect(self._on_item_changed)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        self.table.resizeColumnsToContents()
        for j, cap in ((3, 260), (6, 420)):
            self.table.setColumnWidth(j, min(self.table.columnWidth(j), cap))
        self.table.setSortingEnabled(True)
        lay.addWidget(self.table, 1)

        self.selection_summary = QLabel("")
        theme.set_role(self.selection_summary, "muted")
        lay.addWidget(self.selection_summary)
        self._update_selection_summary()

        btns = QHBoxLayout()
        b_copy = QPushButton("Copy selected rows")
        b_copy.clicked.connect(self._copy)
        b_md = QPushButton("Export Markdown…")
        b_md.setToolTip("Readable report grouped by status (opens in any text editor or renders on GitHub)")
        b_md.clicked.connect(lambda: self._export("md"))
        b_csv = QPushButton("Export CSV…")
        b_csv.setToolTip("One row per file, for Excel or R")
        b_csv.clicked.connect(lambda: self._export("csv"))
        self.btn_apply = QPushButton("Apply filter")
        theme.set_role(self.btn_apply, "primary")
        self.btn_apply.clicked.connect(self.accept)
        self.btn_close = QPushButton("Cancel" if selection_mode else "Close")
        self.btn_close.clicked.connect(self.reject if selection_mode else self.accept)
        btns.addWidget(b_copy)
        btns.addStretch(1)
        btns.addWidget(b_md)
        btns.addWidget(b_csv)
        btns.addWidget(self.btn_close)
        btns.addWidget(self.btn_apply)
        lay.addLayout(btns)

    # ---- selection state & API
    @property
    def selected_excluded_datasets(self) -> List[str]:
        return sorted(self._excluded_datasets)

    @property
    def selected_excluded_names(self) -> Set[str]:
        return set(self._excluded_names)

    @property
    def selected_excluded_uids(self) -> Set[str]:
        return set(self._excluded_uids)

    def to_dataset_filter(self):
        return make_dataset_filter(
            exclude_datasets=self.selected_excluded_datasets or None,
            exclude_names=self.selected_excluded_names or None,
            exclude_uids=self.selected_excluded_uids or None,
        )

    def _excluded_datasets_lower(self) -> Set[str]:
        return {s.strip().lower() for s in self._excluded_datasets if s and s.strip()}

    def _excluded_names_lower(self) -> Set[str]:
        return {s.strip().lower() for s in self._excluded_names if s and s.strip()}

    def _remove_excluded_datasets(self, *names: str) -> None:
        targets = {n.strip().lower() for n in names if n and n.strip()}
        if targets:
            self._excluded_datasets = {
                x for x in self._excluded_datasets if x.strip().lower() not in targets
            }

    def _is_dataset_group_checked(self, ds: str) -> bool:
        exc_ds = self._excluded_datasets_lower()
        ds_low = ds.lower()
        if ds_low in exc_ds:
            return False
        group_entries = [
            e for e in self._entries
            if e["status"] == STATUS_MATCHED and e["dataset"].lower() == ds_low
        ]
        if group_entries and all(
            str(e.get("raw_dataset") or e["dataset"]).lower() in exc_ds
            for e in group_entries
        ):
            return False
        return True

    def _is_entry_included(self, meta: Optional[dict]) -> bool:
        if not meta or meta["status"] != STATUS_MATCHED:
            return False
        exc_ds = self._excluded_datasets_lower()
        ds_low = str(meta.get("dataset") or "").lower()
        raw_low = str(meta.get("raw_dataset") or meta.get("dataset") or "").lower()
        if ds_low in exc_ds or raw_low in exc_ds:
            return False
        if str(meta.get("name") or "").lower() in self._excluded_names_lower():
            return False
        uid = _norm_uid(meta.get("uid", ""))
        if uid and uid in {_norm_uid(u) for u in self._excluded_uids}:
            return False
        return True

    def _exclude_entry(self, meta: dict):
        uid = str(meta.get("uid") or "")
        if uid:
            self._excluded_uids.add(uid)
        else:
            self._excluded_names.add(meta["name"])

    def _include_entry(
        self,
        meta: dict,
        *,
        dataset_being_enabled: Optional[str] = None,
        exclude_row: Optional[int] = None,
    ):
        uid = _norm_uid(meta.get("uid", ""))
        if uid:
            self._excluded_uids = {u for u in self._excluded_uids if _norm_uid(u) != uid}
        name_low = str(meta.get("name") or "").lower()
        if name_low in self._excluded_names_lower():
            self._excluded_names = {n for n in self._excluded_names if n.strip().lower() != name_low}
            ds_enabled_low = dataset_being_enabled.lower() if dataset_being_enabled is not None else None
            for r in range(self.table.rowCount()):
                if exclude_row is not None and r == exclude_row:
                    continue
                other = self._row_meta(r)
                if not other or other["status"] != STATUS_MATCHED:
                    continue
                if ds_enabled_low is not None and other["dataset"].lower() == ds_enabled_low:
                    continue
                if other["name"].lower() == name_low and (not uid or _norm_uid(other.get("uid", "")) != uid):
                    self._exclude_entry(other)

    def _row_meta(self, r: int) -> Optional[dict]:
        it = self.table.item(r, 0)
        return it.data(Qt.ItemDataRole.UserRole) if it is not None else None

    def _sync_table_from_state(self):
        self._updating_checks = True
        try:
            for r in range(self.table.rowCount()):
                meta = self._row_meta(r)
                if not meta or meta["status"] != STATUS_MATCHED:
                    continue
                it = self.table.item(r, 0)
                inc = self._is_entry_included(meta)
                it.setCheckState(Qt.CheckState.Checked if inc else Qt.CheckState.Unchecked)
            for ds, cb in self.dataset_checks.items():
                cb.blockSignals(True)
                cb.setChecked(self._is_dataset_group_checked(ds))
                cb.blockSignals(False)
        finally:
            self._updating_checks = False
        self._update_selection_summary()

    def _update_selection_summary(self):
        total = 0
        included = 0
        for r in range(self.table.rowCount()):
            meta = self._row_meta(r)
            if not meta or meta["status"] != STATUS_MATCHED:
                continue
            total += 1
            if self.table.item(r, 0).checkState() == Qt.CheckState.Checked:
                included += 1
        self.selection_summary.setText(f"Included in memory: {included} / {total} matched recording(s)")

    def _on_dataset_toggled(self, dataset: str, checked: bool):
        canon = next((k for k in self.dataset_checks if k.lower() == dataset.lower()), dataset)
        canon_low = canon.lower()
        target_low = dataset.lower()
        if checked:
            to_clear = {canon, dataset}
            for e in self._entries:
                if e["status"] == STATUS_MATCHED and e["dataset"].lower() == canon_low:
                    to_clear.add(str(e.get("raw_dataset") or e["dataset"]))
            self._remove_excluded_datasets(*to_clear)
            for r in range(self.table.rowCount()):
                meta = self._row_meta(r)
                if not meta or meta["status"] != STATUS_MATCHED:
                    continue
                if meta["dataset"].lower() == canon_low or str(meta.get("raw_dataset") or "").lower() == target_low:
                    self._include_entry(meta, dataset_being_enabled=meta["dataset"])
        else:
            if canon_low not in self._excluded_datasets_lower():
                self._excluded_datasets.add(canon)
        self._sync_table_from_state()

    def set_dataset_included(self, dataset: str, included: bool):
        canon = next((k for k in self.dataset_checks if k.lower() == dataset.lower()), dataset)
        cb = self.dataset_checks.get(canon)
        if cb is not None and cb.isChecked() != bool(included):
            cb.setChecked(bool(included))
        else:
            self._on_dataset_toggled(canon, bool(included))

    def set_recording_included(self, name: str, included: bool):
        target_uid = _norm_uid(name)
        target_low = name.lower()
        for r in range(self.table.rowCount()):
            meta = self._row_meta(r)
            if not meta or meta["status"] != STATUS_MATCHED:
                continue
            row_uid = _norm_uid(meta.get("uid", ""))
            if (row_uid and row_uid == target_uid) or meta["name"].lower() == target_low:
                self.table.item(r, 0).setCheckState(
                    Qt.CheckState.Checked if included else Qt.CheckState.Unchecked
                )
                return

    def _on_item_changed(self, item: QTableWidgetItem):
        if self._updating_checks or item.column() != 0:
            return
        meta = item.data(Qt.ItemDataRole.UserRole)
        if not meta or meta["status"] != STATUS_MATCHED:
            return
        checked = item.checkState() == Qt.CheckState.Checked
        ds = meta["dataset"]
        raw_ds = str(meta.get("raw_dataset") or ds)
        row = item.row()
        if checked:
            exc_ds = self._excluded_datasets_lower()
            if ds.lower() in exc_ds or raw_ds.lower() in exc_ds:
                self._remove_excluded_datasets(ds, raw_ds)
                for r in range(self.table.rowCount()):
                    other = self._row_meta(r)
                    if r != row and other and other["status"] == STATUS_MATCHED and other["dataset"].lower() == ds.lower():
                        if self.table.item(r, 0).checkState() != Qt.CheckState.Checked:
                            self._exclude_entry(other)
            self._include_entry(meta, exclude_row=row)
        else:
            self._exclude_entry(meta)
        cb = self.dataset_checks.get(ds)
        if cb is not None:
            cb.blockSignals(True)
            cb.setChecked(self._is_dataset_group_checked(ds))
            cb.blockSignals(False)
        self._update_selection_summary()

    def include_all(self):
        self._excluded_datasets.clear()
        self._excluded_names.clear()
        self._excluded_uids.clear()
        self._sync_table_from_state()

    def exclude_visible(self):
        for r in range(self.table.rowCount()):
            if self.table.isRowHidden(r):
                continue
            meta = self._row_meta(r)
            if meta and meta["status"] == STATUS_MATCHED:
                self._exclude_entry(meta)
        self._sync_table_from_state()

    def include_only_visible(self):
        self._excluded_datasets.clear()
        self._excluded_names.clear()
        self._excluded_uids.clear()
        for r in range(self.table.rowCount()):
            meta = self._row_meta(r)
            if not meta or meta["status"] != STATUS_MATCHED:
                continue
            if self.table.isRowHidden(r):
                self._exclude_entry(meta)
        self._sync_table_from_state()

    # ---- filter & export
    def _apply_filter(self):
        status = self.filter_status.currentData()
        text = self.filter_text.text().strip().lower()
        for r in range(self.table.rowCount()):
            vals = [self.table.item(r, c).toolTip() or self.table.item(r, c).text() for c in range(1, len(TABLE_COLUMNS))]
            show = (not status or vals[0] == status) and (not text or any(text in v.lower() for v in vals[1:]))
            self.table.setRowHidden(r, not show)

    def _copy(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            rows = [r for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)]
        text = "\n".join(
            "\t".join(self.table.item(r, c).toolTip() for c in range(1, len(TABLE_COLUMNS))) for r in rows
        )
        QGuiApplication.clipboard().setText("\t".join(TABLE_COLUMNS[1:]) + "\n" + text)

    def _export(self, kind: str):
        default_dir = self.folders[0] if self.folders else os.getcwd()
        stamp = datetime.now().strftime("%Y%m%d")
        if kind == "md":
            path, _ = QFileDialog.getSaveFileName(
                self, "Export report", os.path.join(default_dir, f"epg_training_data_{stamp}.md"),
                "Markdown (*.md);;Text (*.txt)",
            )
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export table", os.path.join(default_dir, f"epg_training_data_{stamp}.csv"),
                "CSV (*.csv)",
            )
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
