"""Settings dialog for annotation waveforms: codes, names, keys, colours and how
each code is used for model training."""
from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional

from PyQt6.QtGui import QColor, QKeySequence
from PyQt6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QKeySequenceEdit,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget, QToolButton, QVBoxLayout, QWidget,
)

from . import theme
from .epg_io import (
    CLASS_NAMES, END_CODES, EXTRA_COLORS, TRAIN_CONTINUE, TRAIN_IGNORE, WaveformDef, default_waveforms, waveforms,
)

SETTINGS_KEY = "waveforms_v1"
TRAIN_OPTIONS = [(n, f"Model class: {n}") for n in CLASS_NAMES] + [
    (TRAIN_CONTINUE, "Part of the previous waveform"), (TRAIN_IGNORE, "Not used for training")]


def load_waveforms(settings) -> List[WaveformDef]:
    raw = settings.value(SETTINGS_KEY, "")
    if raw:
        try:
            defs = [WaveformDef.from_dict(d) for d in json.loads(raw)]
            if not any(int(w.code) in END_CODES for w in defs):
                used_keys = {w.key.upper() for w in defs if w.key}
                defs.append(
                    WaveformDef(
                        12,
                        "End",
                        "End of recording",
                        "#D9665B",
                        "" if "F12" in used_keys else "F12",
                        True,
                        TRAIN_IGNORE,
                    )
                )
            return defs
        except (ValueError, TypeError, KeyError):
            pass
    return default_waveforms()


def save_waveforms(settings, defs: Iterable[WaveformDef]) -> None:
    settings.setValue(SETTINGS_KEY, json.dumps([w.to_dict() for w in defs]))


def key_text(key: str) -> str:
    """Human-readable key label for buttons and menus."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText) if key else ""


class _ColorButton(QPushButton):
    def __init__(self, color: str):
        super().__init__()
        self.setFixedWidth(64)
        self.set_color(color)
        self.clicked.connect(self._pick)

    def set_color(self, color: str):
        self.color = QColor(color).name().upper()
        self.setText(self.color)
        txt = "#101010" if QColor(self.color).lightness() > 120 else "#ffffff"
        self.setStyleSheet(f"QPushButton {{ background: {self.color}; color: {txt}; border: 1px solid {theme.BORDER}; "
                           f"font-size: 8pt; padding: 2px; }}")

    def _pick(self):
        c = QColorDialog.getColor(QColor(self.color), self, "Waveform colour")
        if c.isValid():
            self.set_color(c.name())


class _KeyEdit(QWidget):
    """Single-key shortcut editor with a clear button."""

    def __init__(self, key: str):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self.edit = QKeySequenceEdit(QKeySequence(key))
        if hasattr(self.edit, "setMaximumSequenceLength"):
            self.edit.setMaximumSequenceLength(1)
        self.edit.editingFinished.connect(self._trim)
        clear = QToolButton()
        clear.setText("×")
        clear.setFixedWidth(24)
        clear.setAutoRaise(True)
        clear.setToolTip("No key")
        clear.clicked.connect(self.edit.clear)
        h.addWidget(self.edit, 1)
        h.addWidget(clear)

    def _trim(self):
        seq = self.edit.keySequence()
        if seq.count() > 1:
            self.edit.setKeySequence(QKeySequence(seq[0]))

    def key(self) -> str:
        seq = self.edit.keySequence()
        if seq.isEmpty():
            return ""
        return QKeySequence(seq[0]).toString(QKeySequence.SequenceFormat.PortableText)


class WaveformSettingsDialog(QDialog):
    COLS = ["Code", "Name", "Description", "Key", "Colour", "Button", "Training label"]

    def __init__(self, parent=None, reserved_keys: Optional[Dict[str, str]] = None):
        super().__init__(parent)
        self.setWindowTitle("Waveforms and keys")
        self.resize(980, 560)
        self.reserved = {QKeySequence(k).toString(QKeySequence.SequenceFormat.PortableText): v
                         for k, v in (reserved_keys or {}).items()}
        self.result_defs: List[WaveformDef] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        intro = QLabel("Codes are written to .ANA files exactly as entered, so keep the Stylet+ codes for standard "
                       "waveforms (codes <b>12</b> and <b>99</b> mark the end of a recording—change End from 12 to 99 "
                       "here if your lab uses 99). You can customize names, descriptions, colours, buttons, and "
                       "keyboard shortcuts freely. <b>Training label</b> decides how a code is used when training or "
                       "evaluating models: as one of the seven model classes, as part of the waveform before it (how "
                       "DiscoEPG treats pd subphases), or not at all.")
        intro.setWordWrap(True)
        theme.set_role(intro, "muted")
        lay.addWidget(intro)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        hh = self.table.horizontalHeader()
        for i, mode in enumerate([QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Interactive,
                                  QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.Interactive,
                                  QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.ResizeToContents,
                                  QHeaderView.ResizeMode.Interactive]):
            hh.setSectionResizeMode(i, mode)
        self.table.setColumnWidth(1, 110)
        self.table.setColumnWidth(3, 130)
        self.table.setColumnWidth(6, 230)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        b_add = QPushButton("Add waveform")
        b_add.clicked.connect(self.add_row)
        b_del = QPushButton("Remove selected")
        b_del.clicked.connect(self.remove_selected)
        b_def = QPushButton("Restore defaults")
        b_def.clicked.connect(self.restore_defaults)
        row.addWidget(b_add)
        row.addWidget(b_del)
        row.addStretch(1)
        row.addWidget(b_def)
        lay.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._fill(waveforms())

    # ------------------------------------------------------------------
    def _fill(self, defs: List[WaveformDef]):
        self.table.setRowCount(0)
        for w in defs:
            self._append(w)

    def _append(self, w: WaveformDef):
        r = self.table.rowCount()
        self.table.insertRow(r)
        code = QSpinBox()
        code.setRange(1, 999)
        code.setValue(int(w.code))
        code.setProperty("stepper", True)
        self.table.setCellWidget(r, 0, code)
        self.table.setCellWidget(r, 1, QLineEdit(w.name))
        self.table.setCellWidget(r, 2, QLineEdit(w.desc))
        self.table.setCellWidget(r, 3, _KeyEdit(w.key))
        self.table.setCellWidget(r, 4, _ColorButton(w.color))
        chk_box = QWidget()
        ch = QHBoxLayout(chk_box)
        ch.setContentsMargins(8, 0, 0, 0)
        chk = QCheckBox()
        chk.setChecked(w.button)
        chk.setToolTip("Show a button for this waveform in the Annotate tab")
        ch.addWidget(chk)
        self.table.setCellWidget(r, 5, chk_box)
        combo = QComboBox()
        for val, label in TRAIN_OPTIONS:
            combo.addItem(label, val)
        idx = combo.findData(TRAIN_IGNORE if int(w.code) in END_CODES else w.train_as)
        combo.setCurrentIndex(idx if idx >= 0 else combo.findData(TRAIN_IGNORE))
        self._sync_end_train_combo(int(w.code), combo)
        code.valueChanged.connect(lambda val, cb=combo: self._sync_end_train_combo(int(val), cb))
        self.table.setCellWidget(r, 6, combo)

    @staticmethod
    def _sync_end_train_combo(code_val: int, combo: QComboBox):
        is_end = code_val in END_CODES
        if is_end:
            idx = combo.findData(TRAIN_IGNORE)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.setToolTip("End-of-recording codes (12 / 99) mark the end of labelled signal and are not trained as a class.")
        else:
            combo.setToolTip("")
        combo.setEnabled(not is_end)

    def _row_def(self, r: int) -> WaveformDef:
        return WaveformDef(
            code=self.table.cellWidget(r, 0).value(),
            name=self.table.cellWidget(r, 1).text().strip(),
            desc=self.table.cellWidget(r, 2).text().strip(),
            key=self.table.cellWidget(r, 3).key(),
            color=self.table.cellWidget(r, 4).color,
            button=self.table.cellWidget(r, 5).findChild(QCheckBox).isChecked(),
            train_as=self.table.cellWidget(r, 6).currentData(),
        )

    def add_row(self):
        used = {self._row_def(r).code for r in range(self.table.rowCount())}
        code = next(c for c in range(13, 999) if c not in used and c not in END_CODES)
        colors_used = {self._row_def(r).color.upper() for r in range(self.table.rowCount())}
        color = next((c for c in EXTRA_COLORS if c.upper() not in colors_used), EXTRA_COLORS[0])
        self._append(WaveformDef(code, f"W{code}", "", color, "", True, TRAIN_IGNORE))
        self.table.scrollToBottom()
        self.table.cellWidget(self.table.rowCount() - 1, 1).setFocus()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            QMessageBox.information(self, "Remove waveform", "Select a row first (click its row in the table).")
            return
        for r in rows:
            self.table.removeRow(r)

    def restore_defaults(self):
        if QMessageBox.question(self, "Restore defaults", "Replace all waveforms, keys and colours with the defaults?") \
                == QMessageBox.StandardButton.Yes:
            self._fill(default_waveforms())

    def validate(self) -> Optional[str]:
        defs = [self._row_def(r) for r in range(self.table.rowCount())]
        if not defs:
            return "Define at least one waveform."
        codes, names, keys = {}, {}, {}
        for w in defs:
            if w.code in END_CODES:
                w.train_as = TRAIN_IGNORE
            if w.code in codes:
                return f"Code {w.code} is used twice ({codes[w.code]} and {w.name})."
            codes[w.code] = w.name or f"#{w.code}"
            if not w.name:
                return f"Code {w.code} needs a name."
            if w.name.lower() in names:
                return f"The name '{w.name}' is used twice."
            names[w.name.lower()] = w.code
            if w.key:
                if w.key in keys:
                    return f"Key {key_text(w.key)} is assigned to both {keys[w.key]} and {w.name}."
                if w.key in self.reserved:
                    return f"Key {key_text(w.key)} is already used for '{self.reserved[w.key]}'."
                keys[w.key] = w.name
        self.result_defs = defs
        return None

    def accept(self):
        err = self.validate()
        if err:
            QMessageBox.warning(self, "Check waveform settings", err)
            return
        super().accept()
