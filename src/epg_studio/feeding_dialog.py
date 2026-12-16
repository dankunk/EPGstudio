"""PyQt6 dialog for selecting annotations, computing EPG feeding variables,
switching between Long and Wide views, and exporting to CSV / XLSX.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from PyQt6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
)
from PyQt6.QtGui import QBrush, QColor, QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .epg_io import read_ana
from .feeding_vars import (
    CITATIONS_TEXT,
    VARIABLE_BY_CODE,
    AnnotationSource,
    FeedingResult,
    FeedingVarConfig,
    compute_feeding_variables,
    export_csv,
    export_xlsx,
)


def scan_ana_folder(folder: str | Path) -> list[Path]:
    """Recursively discover reviewed ``.ANA`` files inside ``folder`` (strictly read-only,
    always excluding unreviewed ``*_pred.ANA`` prediction outputs)."""
    root = Path(folder)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in sorted(filenames):
            low = fname.lower()
            if not low.endswith(".ana") or low.endswith("_pred.ana"):
                continue
            found.append(Path(dirpath) / fname)
    found.sort(key=lambda p: os.path.normcase(str(p)))
    return found


class FeedingTableModel(QAbstractTableModel):
    """Virtualized read-only table model wrapping a pandas DataFrame."""

    def __init__(self, df: pd.DataFrame | None = None, parent=None) -> None:
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    def set_dataframe(self, df: pd.DataFrame) -> None:
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def dataframe(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return int(len(self._df))

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return int(len(self._df.columns))

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if orientation == Qt.Orientation.Horizontal:
            if not (0 <= section < len(self._df.columns)):
                return None
            col_name = str(self._df.columns[section])
            if role == Qt.ItemDataRole.DisplayRole:
                return col_name
            if role == Qt.ItemDataRole.ToolTipRole:
                vdef = VARIABLE_BY_CODE.get(col_name)
                if vdef is not None:
                    return f"{vdef.variable_code}: {vdef.variable_name}\nFormula: {vdef.formula_summary}"
                return col_name
        elif orientation == Qt.Orientation.Vertical and role == Qt.ItemDataRole.DisplayRole:
            return str(section + 1)
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        if not (0 <= r < len(self._df) and 0 <= c < len(self._df.columns)):
            return None

        col_name = str(self._df.columns[c])
        val = self._df.iloc[r, c]
        is_na = False
        if val is None or val is pd.NA:
            is_na = True
        elif isinstance(val, (float, np.floating)):
            is_na = not math.isfinite(float(val))
        else:
            try:
                is_na = bool(pd.isna(val))
            except (TypeError, ValueError):
                is_na = False

        if role == Qt.ItemDataRole.DisplayRole:
            if is_na:
                return ""
            if isinstance(val, (bool, np.bool_)):
                return str(bool(val))
            if isinstance(val, (int, np.integer)):
                return str(int(val))
            if isinstance(val, (float, np.floating)):
                fval = float(val)
                if col_name == "variable_id":
                    return str(int(round(fval)))
                return f"{fval:.4f}"
            return str(val)

        if role == Qt.ItemDataRole.UserRole:
            if is_na:
                return float("-inf") if pd.api.types.is_numeric_dtype(self._df.iloc[:, c]) else ""
            if isinstance(val, (int, np.integer)):
                return float(int(val))
            if isinstance(val, (float, np.floating)):
                return float(val)
            return str(val).lower()

        if role == Qt.ItemDataRole.TextAlignmentRole:
            if isinstance(val, (int, float, np.integer, np.floating)) or (
                is_na and pd.api.types.is_numeric_dtype(self._df.iloc[:, c])
            ):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        if role == Qt.ItemDataRole.ToolTipRole:
            parts: list[str] = []
            if is_na:
                parts.append("Value: N/A")
            elif isinstance(val, (float, np.floating)):
                parts.append(f"Value: {float(val):.8g}")
            else:
                parts.append(f"Value: {val}")
            vdef = VARIABLE_BY_CODE.get(col_name)
            if vdef is None and "variable_code" in self._df.columns:
                vcode = str(self._df.iloc[r, self._df.columns.get_loc("variable_code")])
                vdef = VARIABLE_BY_CODE.get(vcode)
            if vdef is not None:
                parts.append(f"{vdef.variable_code} — {vdef.variable_name}")
                parts.append(f"Formula: {vdef.formula_summary}")
            return "\n".join(parts)

        if role == Qt.ItemDataRole.ForegroundRole and is_na:
            return QBrush(QColor(theme.MUTED))

        return None


class FeedingFilterProxyModel(QSortFilterProxyModel):
    """Case-insensitive substring search across all columns + numeric UserRole sorting."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._query = ""
        self.setSortRole(Qt.ItemDataRole.UserRole)

    def set_search_text(self, text: str) -> None:
        q = text.strip().lower()
        if q != self._query:
            self._query = q
            self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        if not self._query:
            return True
        model = self.sourceModel()
        if model is None:
            return True
        cols = model.columnCount()
        for c in range(cols):
            idx = model.index(source_row, c, source_parent)
            txt = model.data(idx, Qt.ItemDataRole.DisplayRole)
            if txt and self._query in str(txt).lower():
                return True
        return False


class FeedingVariablesDialog(QDialog):
    """Interactive dialog for computing, viewing, and exporting aphid feeding variables."""

    def __init__(
        self,
        parent=None,
        available_sources: list[AnnotationSource] | None = None,
        default_roots: list[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Aphid Feeding Variables")
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1320, 780)

        self._default_roots = [str(r) for r in (default_roots or []) if r]
        self._sources: list[AnnotationSource] = []
        self._result: FeedingResult | None = None
        self._active_view: Literal["long", "wide_rows", "wide_cols"] = "wide_rows"
        self._last_elapsed_ms: float = 0.0

        self._build_ui()

        if available_sources:
            self.add_sources(available_sources, checked=True)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(12, 12, 12, 12)
        root_lay.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root_lay.addWidget(splitter, 1)

        # === LEFT PANE ===
        left = QWidget(self)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(8)

        src_group = QGroupBox("Annotation Sources", left)
        src_lay = QVBoxLayout(src_group)
        src_lay.setSpacing(6)

        btn_row1 = QHBoxLayout()
        self.btn_add_folder = QPushButton("Add Folder (.ANA)…")
        self.btn_add_folder.clicked.connect(self._on_add_folder)
        self.btn_add_files = QPushButton("Add .ANA Files…")
        self.btn_add_files.clicked.connect(self._on_add_files)
        btn_row1.addWidget(self.btn_add_folder)
        btn_row1.addWidget(self.btn_add_files)
        btn_row1.addStretch(1)
        src_lay.addLayout(btn_row1)

        src_note = QLabel("Use manually reviewed .ANA annotations (unreviewed *_pred.ANA files are excluded).")
        src_note.setWordWrap(True)
        theme.set_role(src_note, "muted")
        src_lay.addWidget(src_note)

        btn_row2 = QHBoxLayout()
        self.btn_select_all = QPushButton("All")
        self.btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_select_none = QPushButton("None")
        self.btn_select_none.clicked.connect(lambda: self._set_all_checked(False))
        self.btn_clear_unchecked = QPushButton("Clear Unchecked")
        self.btn_clear_unchecked.clicked.connect(self._clear_unchecked)
        self.src_search = QLineEdit()
        self.src_search.setPlaceholderText("Filter sources…")
        self.src_search.textChanged.connect(self._filter_sources_table)
        btn_row2.addWidget(self.btn_select_all)
        btn_row2.addWidget(self.btn_select_none)
        btn_row2.addWidget(self.btn_clear_unchecked)
        btn_row2.addWidget(self.src_search, 1)
        src_lay.addLayout(btn_row2)

        self.sources_table = QTableWidget(0, 5, src_group)
        self.sources_table.setHorizontalHeaderLabels(["Use", "Name", "Dataset", "Treatment", "Source"])
        self.sources_table.verticalHeader().setVisible(False)
        self.sources_table.setAlternatingRowColors(True)
        self.sources_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.sources_table.setWordWrap(False)
        self.sources_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.sources_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        sh = self.sources_table.horizontalHeader()
        sh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        sh.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.sources_table.setColumnWidth(1, 150)
        self.sources_table.setColumnWidth(2, 110)
        self.sources_table.setColumnWidth(3, 95)
        self.sources_table.itemChanged.connect(self._on_source_item_changed)
        src_lay.addWidget(self.sources_table, 1)

        left_lay.addWidget(src_group, 1)

        # Options GroupBox
        opt_group = QGroupBox("Calculation Options", left)
        opt_form = QFormLayout(opt_group)
        opt_form.setSpacing(6)

        self.unit_combo = QComboBox()
        self.unit_combo.addItem("Minutes (min)", "min")
        self.unit_combo.addItem("Seconds (s)", "s")
        opt_form.addRow("Duration unit:", self.unit_combo)

        self.chk_truncated = QCheckBox("Walker et al. (2024) truncated wave criterion")
        self.chk_truncated.setChecked(True)
        self.chk_truncated.setToolTip(
            "Adjust mean and median when final waveform before End is E1, E2, F, or G"
        )
        opt_form.addRow("Truncation:", self.chk_truncated)

        self.temporal_combo = QComboBox()
        self.temporal_combo.addItem("Overall (all variables)", "overall")
        self.temporal_combo.addItem("Discrete by hour (Hour1..N)", "discrete")
        self.temporal_combo.addItem("Cumulative by hour (Hour0-1..0-N)", "cumulative")
        opt_form.addRow("Temporal mode:", self.temporal_combo)

        left_lay.addWidget(opt_group)

        self.btn_compute = QPushButton("Compute Feeding Variables")
        theme.set_role(self.btn_compute, "primary")
        self.btn_compute.clicked.connect(self.compute)
        left_lay.addWidget(self.btn_compute)

        # === RIGHT PANE ===
        right = QWidget(self)
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(6, 0, 0, 0)
        right_lay.setSpacing(8)

        view_bar = QHBoxLayout()
        view_bar.setSpacing(6)
        view_bar.addWidget(QLabel("View:"))

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.btn_view_long = QPushButton("Long")
        self.btn_view_wide_rows = QPushButton("Wide (Recordings as Rows)")
        self.btn_view_wide_cols = QPushButton("Wide (Variables as Rows)")
        for btn, vname in (
            (self.btn_view_long, "long"),
            (self.btn_view_wide_rows, "wide_rows"),
            (self.btn_view_wide_cols, "wide_cols"),
        ):
            btn.setCheckable(True)
            self.view_group.addButton(btn)
            btn.clicked.connect(lambda _checked, v=vname: self.set_view(v))
            view_bar.addWidget(btn)
        self.btn_view_wide_rows.setChecked(True)

        self.result_search = QLineEdit()
        self.result_search.setPlaceholderText("Search results…")
        self.result_search.textChanged.connect(self._on_result_search)
        view_bar.addWidget(self.result_search, 1)

        self.dim_badge = QLabel("0 rows × 0 cols")
        theme.set_role(self.dim_badge, "muted")
        view_bar.addWidget(self.dim_badge)
        right_lay.addLayout(view_bar)

        self.table_model = FeedingTableModel(parent=self)
        self.proxy_model = FeedingFilterProxyModel(parent=self)
        self.proxy_model.setSourceModel(self.table_model)

        self.result_table = QTableView(right)
        self.result_table.setModel(self.proxy_model)
        self.result_table.setAlternatingRowColors(True)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.result_table.setWordWrap(False)
        self.result_table.setSortingEnabled(True)
        rh = self.result_table.horizontalHeader()
        rh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        rh.setStretchLastSection(False)
        self.result_table.verticalHeader().setDefaultSectionSize(24)
        right_lay.addWidget(self.result_table, 1)

        # Summary & warnings bar
        summary_bar = QHBoxLayout()
        self.summary_label = QLabel("Select annotation sources and click Compute Feeding Variables.")
        theme.set_role(self.summary_label, "muted")
        self.btn_warnings = QPushButton("Warnings (0)")
        self.btn_warnings.setEnabled(False)
        self.btn_warnings.clicked.connect(self._show_warnings)
        summary_bar.addWidget(self.summary_label, 1)
        summary_bar.addWidget(self.btn_warnings)
        right_lay.addLayout(summary_bar)

        # Action / export bar
        action_bar = QHBoxLayout()
        self.btn_copy_csv = QPushButton("Copy Table")
        self.btn_copy_csv.setEnabled(False)
        self.btn_copy_csv.clicked.connect(self._copy_active_table)
        self.btn_export_csv = QPushButton("Export CSV…")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_xlsx = QPushButton("Export XLSX…")
        self.btn_export_xlsx.setEnabled(False)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        self.btn_citations = QPushButton("Citations && Licenses…")
        self.btn_citations.clicked.connect(self._show_citations)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)

        action_bar.addWidget(self.btn_copy_csv)
        action_bar.addWidget(self.btn_citations)
        action_bar.addStretch(1)
        action_bar.addWidget(self.btn_export_csv)
        action_bar.addWidget(self.btn_export_xlsx)
        action_bar.addWidget(self.btn_close)
        right_lay.addLayout(action_bar)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        splitter.setSizes([410, 880])

    # ------------------------------------------------------------------
    # Source Management
    # ------------------------------------------------------------------

    def add_sources(self, sources: Sequence[AnnotationSource], *, checked: bool = True) -> int:
        """Append ``AnnotationSource`` items to the selector table (deduped by non-None source_path)."""
        existing_paths = {
            os.path.normcase(s.source_path)
            for s in self._sources
            if s.source_path is not None
        }
        added = 0
        self.sources_table.blockSignals(True)
        try:
            for src in sources:
                if src.source_path is not None:
                    norm_path = os.path.normcase(src.source_path)
                    if norm_path in existing_paths:
                        continue
                    existing_paths.add(norm_path)
                row_idx = len(self._sources)
                self._sources.append(src)
                self.sources_table.insertRow(row_idx)

                chk_item = QTableWidgetItem()
                chk_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                )
                chk_item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                self.sources_table.setItem(row_idx, 0, chk_item)

                name_item = QTableWidgetItem(src.name)
                name_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                name_item.setToolTip(src.source_path or src.name)
                self.sources_table.setItem(row_idx, 1, name_item)

                ds_item = QTableWidgetItem(src.dataset or "")
                ds_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.sources_table.setItem(row_idx, 2, ds_item)

                tr_item = QTableWidgetItem(src.treatment or "")
                tr_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEditable
                )
                self.sources_table.setItem(row_idx, 3, tr_item)

                src_lbl = Path(src.source_path).name if src.source_path else "In-memory"
                path_item = QTableWidgetItem(src_lbl)
                path_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                path_item.setToolTip(src.source_path or "In-memory annotation points")
                self.sources_table.setItem(row_idx, 4, path_item)
                added += 1
        finally:
            self.sources_table.blockSignals(False)
        self._filter_sources_table()
        return added

    def add_ana_files(self, paths: Sequence[str | Path]) -> int:
        """Read ``.ANA`` files strictly read-only and add them as ``AnnotationSource``s."""
        new_sources: list[AnnotationSource] = []
        load_errors: list[str] = []
        for p in paths:
            path_obj = Path(p)
            if not path_obj.is_file():
                continue
            try:
                ana = read_ana(str(path_obj))
            except (OSError, ValueError) as exc:
                load_errors.append(f"{path_obj.name}: {exc}")
                continue
            new_sources.append(
                AnnotationSource(
                    name=path_obj.stem,
                    points=ana.points,
                    source_path=str(path_obj),
                    fs=100.0,
                    dataset=path_obj.parent.name,
                )
            )
        added = self.add_sources(new_sources, checked=True)
        if load_errors:
            QMessageBox.warning(
                self,
                "Failed to read some .ANA files",
                "\n".join(load_errors[:20]),
            )
        return added

    def _on_source_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 3:
            row = item.row()
            if 0 <= row < len(self._sources):
                txt = item.text().strip()
                self._sources[row].treatment = txt or None

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.sources_table.rowCount()):
            if not self.sources_table.isRowHidden(r):
                it = self.sources_table.item(r, 0)
                if it is not None:
                    it.setCheckState(state)

    def _clear_unchecked(self) -> None:
        kept: list[tuple[AnnotationSource, bool]] = []
        for r, src in enumerate(self._sources):
            it = self.sources_table.item(r, 0)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                kept.append((src, True))
        self._sources.clear()
        self.sources_table.setRowCount(0)
        self.add_sources([s for s, _ in kept], checked=True)

    def _filter_sources_table(self) -> None:
        q = self.src_search.text().strip().lower()
        for r in range(self.sources_table.rowCount()):
            if not q:
                self.sources_table.setRowHidden(r, False)
                continue
            row_txt = " ".join(
                (self.sources_table.item(r, c).text() if self.sources_table.item(r, c) else "")
                for c in (1, 2, 3, 4)
            ).lower()
            self.sources_table.setRowHidden(r, q not in row_txt)

    def _initial_browse_dir(self) -> str:
        for root in self._default_roots:
            if os.path.isdir(root):
                return root
        return os.getcwd()

    def _on_add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder Containing .ANA Files",
            self._initial_browse_dir(),
        )
        if not folder:
            return
        paths = scan_ana_folder(folder)
        if not paths:
            QMessageBox.information(self, "No .ANA files found", f"No reviewed .ANA files in:\n{folder}")
            return
        self.add_ana_files(paths)

    def _on_add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select .ANA Annotation Files",
            self._initial_browse_dir(),
            "Stylet+ Annotations (*.ANA *.ana);;All Files (*)",
        )
        if paths:
            self.add_ana_files(paths)

    def selected_sources(self) -> list[AnnotationSource]:
        """Return currently checked ``AnnotationSource`` instances with synced treatments."""
        chosen: list[AnnotationSource] = []
        for r, src in enumerate(self._sources):
            chk = self.sources_table.item(r, 0)
            if chk is not None and chk.checkState() == Qt.CheckState.Checked:
                tr_item = self.sources_table.item(r, 3)
                if tr_item is not None:
                    tr_txt = tr_item.text().strip()
                    src.treatment = tr_txt or None
                chosen.append(src)
        return chosen

    # ------------------------------------------------------------------
    # Configuration & Computation
    # ------------------------------------------------------------------

    def current_config(self) -> FeedingVarConfig:
        unit: Literal["min", "s"] = self.unit_combo.currentData() or "min"
        temporal_mode: Literal["overall", "discrete", "cumulative"] = (
            self.temporal_combo.currentData() or "overall"
        )
        return FeedingVarConfig(
            unit=unit,
            use_truncated_criterion=self.chk_truncated.isChecked(),
            temporal_mode=temporal_mode,
            wide_orientation="variables_as_rows" if self._active_view == "wide_cols" else "recordings_as_rows",
            selected_variables=None,
            include_disco_extras=True,
        )

    def compute(self) -> FeedingResult | None:
        """Compute feeding variables for all checked sources and refresh active table view."""
        chosen = self.selected_sources()
        if not chosen:
            QMessageBox.information(
                self,
                "No sources selected",
                "Check at least one annotation source (or add .ANA files) before computing.",
            )
            return None

        cfg = self.current_config()
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        t0 = time.perf_counter()
        try:
            res = compute_feeding_variables(chosen, cfg)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._last_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._result = res

        self._refresh_view_table()
        self._update_status_bar()
        self.btn_copy_csv.setEnabled(True)
        self.btn_export_csv.setEnabled(True)
        self.btn_export_xlsx.setEnabled(True)
        return res

    # ------------------------------------------------------------------
    # Viewing & Filtering
    # ------------------------------------------------------------------

    def active_view(self) -> Literal["long", "wide_rows", "wide_cols"]:
        return self._active_view

    def set_view(self, view: Literal["long", "wide_rows", "wide_cols"]) -> None:
        if view not in ("long", "wide_rows", "wide_cols"):
            raise ValueError(f"Unsupported view: {view!r}")
        self._active_view = view
        self.btn_view_long.setChecked(view == "long")
        self.btn_view_wide_rows.setChecked(view == "wide_rows")
        self.btn_view_wide_cols.setChecked(view == "wide_cols")
        self._refresh_view_table()

    def active_dataframe(self) -> pd.DataFrame:
        if self._result is None:
            return pd.DataFrame()
        if self._active_view == "long":
            return self._result.long_df
        if self._active_view == "wide_rows":
            return self._result.wide_rows_df
        return self._result.wide_cols_df

    def _refresh_view_table(self) -> None:
        df = self.active_dataframe()
        self.proxy_model.sort(-1)
        self.result_table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table_model.set_dataframe(df)
        self._update_dim_badge()
        if not df.empty:
            header_fm = self.result_table.horizontalHeader().fontMetrics()
            cols_to_size = min(len(df.columns), 14)
            for c in range(cols_to_size):
                self.result_table.resizeColumnToContents(c)
                w = self.result_table.columnWidth(c)
                hdr_w = header_fm.horizontalAdvance(str(df.columns[c])) + 22
                self.result_table.setColumnWidth(c, max(75, hdr_w, min(260, w + 10)))
            for c in range(cols_to_size, len(df.columns)):
                hdr_w = header_fm.horizontalAdvance(str(df.columns[c])) + 22
                self.result_table.setColumnWidth(c, max(84, min(220, hdr_w)))

    def _on_result_search(self, text: str) -> None:
        self.proxy_model.set_search_text(text)
        self._update_dim_badge()

    def _update_dim_badge(self) -> None:
        rows = self.proxy_model.rowCount()
        cols = self.proxy_model.columnCount()
        total_rows = self.table_model.rowCount()
        if rows != total_rows:
            self.dim_badge.setText(f"{rows}/{total_rows} rows × {cols} cols")
        else:
            self.dim_badge.setText(f"{rows} rows × {cols} cols")

    def _update_status_bar(self) -> None:
        if self._result is None:
            return
        n_src = self._result.run_metadata.get("source_count", 0)
        n_vars = len(self._result.run_metadata.get("active_variables", []))
        n_warn = len(self._result.warnings)
        cfg = self._result.config
        if n_vars == 0 and cfg.temporal_mode != "overall":
            self.summary_label.setText(
                f"0 variables matched (mode={cfg.temporal_mode} only computes the 32 core waveform variables) "
                f"| {n_src} source(s) in {self._last_elapsed_ms:.1f} ms"
            )
        else:
            self.summary_label.setText(
                f"Computed {n_src} source(s) in {self._last_elapsed_ms:.1f} ms "
                f"| unit={cfg.unit} | mode={cfg.temporal_mode} "
                f"| truncated={'on' if cfg.use_truncated_criterion else 'off'}"
            )
        self.btn_warnings.setText(f"Warnings ({n_warn})")
        self.btn_warnings.setEnabled(n_warn > 0)

    def _show_warnings(self) -> None:
        if self._result is None or not self._result.warnings:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Computation Warnings ({len(self._result.warnings)})")
        dlg.resize(700, 360)
        lay = QVBoxLayout(dlg)
        txt = QPlainTextEdit("\n".join(self._result.warnings), dlg)
        txt.setReadOnly(True)
        lay.addWidget(txt, 1)
        b_ok = QPushButton("Close", dlg)
        b_ok.clicked.connect(dlg.accept)
        lay.addWidget(b_ok)
        dlg.exec()

    def _show_citations(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Citations & Licenses")
        dlg.resize(720, 420)
        lay = QVBoxLayout(dlg)
        txt = QPlainTextEdit(CITATIONS_TEXT, dlg)
        txt.setReadOnly(True)
        lay.addWidget(txt, 1)
        b_ok = QPushButton("Close", dlg)
        b_ok.clicked.connect(dlg.accept)
        lay.addWidget(b_ok)
        dlg.exec()

    # ------------------------------------------------------------------
    # Export & Clipboard
    # ------------------------------------------------------------------

    def _copy_active_table(self) -> None:
        df = self.active_dataframe()
        if df.empty:
            return
        QGuiApplication.clipboard().setText(df.to_csv(sep="\t", index=False, na_rep=""))

    def export_csv_to(self, path: str | Path) -> Path:
        if self._result is None:
            raise RuntimeError("No computed results available to export.")
        return export_csv(self.active_dataframe(), path)

    def export_xlsx_to(self, path: str | Path) -> Path:
        if self._result is None:
            raise RuntimeError("No computed results available to export.")
        return export_xlsx(self._result, path, view=self._active_view)

    def _default_export_dir(self) -> str:
        for src in self._sources:
            if src.source_path and os.path.isdir(os.path.dirname(src.source_path)):
                return os.path.dirname(src.source_path)
        return self._initial_browse_dir()

    def _on_export_csv(self) -> None:
        if self._result is None:
            return
        default_path = os.path.join(self._default_export_dir(), f"feeding_variables_{self._active_view}.csv")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Feeding Variables (CSV)",
            default_path,
            "CSV (*.csv)",
        )
        if not path:
            return
        try:
            out = self.export_csv_to(path)
        except OSError as exc:
            QMessageBox.critical(self, "CSV export failed", str(exc))
            return
        QMessageBox.information(self, "Exported CSV", f"Saved {out.name}")

    def _on_export_xlsx(self) -> None:
        if self._result is None:
            return
        default_path = os.path.join(self._default_export_dir(), f"feeding_variables_{self._active_view}.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Feeding Variables (XLSX)",
            default_path,
            "Excel Workbook (*.xlsx)",
        )
        if not path:
            return
        try:
            out = self.export_xlsx_to(path)
        except OSError as exc:
            QMessageBox.critical(self, "XLSX export failed", str(exc))
            return
        QMessageBox.information(self, "Exported XLSX", f"Saved {out.name}")
