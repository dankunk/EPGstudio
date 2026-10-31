"""EPG Studio main window: browsing, annotation, training and prediction."""
from __future__ import annotations

import os
import sys
from dataclasses import asdict
from typing import List, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QSettings, Qt, QTimer
from PyQt6.QtGui import QAction, QActionGroup, QColor, QGuiApplication, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDockWidget, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QScrollBar, QSizePolicy,
    QSpinBox, QSplitter, QStackedWidget, QTableView, QTabWidget, QToolBar, QVBoxLayout, QWidget,
)
from scipy import signal as sp_signal

from . import disco, theme
from .decoding import DecoderConfig
from .epg_io import (
    ANNOTATION_CODES, END_CODES, GUIDELINES, AnnotationPoint, check_rules, dense_to_points, discover_recordings,
    hour_number, hourly_sequence, merge_consecutive, points_to_dense, read_ana, read_signal_file,
    read_signal_files, waveform_color, waveform_name, write_ana,
)
from .metrics import evaluate
from .widgets import AnnotationTableModel, MarkerLayer, SegmentBand, envelope
from .workers import TaskWorker

APP_NAME = "EPG Studio"
SPEC_MAX_SEC = 1800.0
UNDO_LIMIT = 200


def _hline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet(f"color: {theme.BORDER};")
    return f


def _muted(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    return theme.set_role(lbl, "muted")


def _button(text: str, role: str = "", tip: str = "") -> QPushButton:
    b = QPushButton(text)
    if role:
        theme.set_role(b, role)
    if tip:
        b.setToolTip(tip)
    return b


class EPGStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("NalamLab", "EPGStudio")
        self.fs: int = int(self.settings.value("fs", 100))
        self.stitch: bool = self.settings.value("stitch", True, type=bool)
        self.insert_at_cursor: bool = self.settings.value("insert_at_cursor", True, type=bool)
        self.data_dir: str = self.settings.value("data_dir", os.path.join(os.getcwd(), "epgData"))
        self.models_dir: str = self.settings.value("models_dir", os.path.join(os.getcwd(), "models"))

        # recording state
        self.file_path = ""
        self.hour_paths: List[str] = []
        self.hour_idx = 0
        self.t = np.zeros(0)
        self.v = np.zeros(0, dtype=np.float32)
        self.t0 = 0.0
        self.t_end = 0.0

        # annotation state
        self.manual: List[AnnotationPoint] = []
        self.pred: List[AnnotationPoint] = []
        self.pred_label = ""
        self.ana_path = ""
        self.ana_encoding = "utf-8"
        self.ana_end_code = 12
        self.dirty = False
        self.undo_stack: List[List[AnnotationPoint]] = []
        self.redo_stack: List[List[AnnotationPoint]] = []
        self.view_mode = "compare"
        self.cursor_t = 0.0
        self.hover_t = 0.0
        self.y_center = 0.0
        self.y_half = 2.5
        self._marker_map: List[int] = []
        self._issues: dict = {}

        self.workers: set = set()
        self._predictor = None
        self._predictor_path = ""
        self._train_history: List[dict] = []

        self.setWindowTitle(APP_NAME)
        self._build_central()
        self._build_dock()
        self._build_toolbar()
        self._build_menu()
        self._build_statusbar()
        self._apply_y()
        self._restore_window()

        self._spec_timer = QTimer(self, singleShot=True, interval=220, timeout=self.update_spectrogram)
        self.refresh_dataset_summary()
        self.refresh_models()
        self._update_enabled()

    # ------------------------------------------------------------------ layout
    def _build_central(self):
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)

        # overview
        self.overview = pg.PlotWidget()
        theme.style_plot(self.overview)
        self.overview.setMouseEnabled(x=False, y=False)
        self.overview.setMinimumHeight(70)
        self.overview.getPlotItem().getAxis("left").setWidth(56)
        self.overview.getPlotItem().showGrid(x=False, y=False)
        self.overview_curve = self.overview.plot(pen=pg.mkPen("#6f8db0", width=1))
        self.overview_band = SegmentBand(y_frac=(0.0, 0.16), alpha=255)
        self.overview.addItem(self.overview_band, ignoreBounds=True)
        self.region = pg.LinearRegionItem([0, 60], brush=pg.mkBrush(79, 163, 224, 45),
                                          pen=pg.mkPen(theme.ACCENT, width=1))
        self.region.setZValue(10)
        self.overview.addItem(self.region, ignoreBounds=True)
        self.region.sigRegionChanged.connect(self._on_region_changed)
        self.overview.scene().sigMouseClicked.connect(self._on_overview_clicked)
        self.splitter.addWidget(self.overview)

        # main trace + y scrollbar
        main_box = QWidget()
        hl = QHBoxLayout(main_box)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(2)
        self.plot = pg.PlotWidget()
        theme.style_plot(self.plot)
        self.plot.setLabel("left", "Signal (V)")
        self.plot.setLabel("bottom", "Time (s)")
        self.plot.getPlotItem().getAxis("left").setWidth(56)
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.plot.viewport().installEventFilter(self)
        self.curve = self.plot.plot(pen=pg.mkPen("#e6ebf0", width=1))
        self.curve.setDownsampling(auto=True, method="peak")
        self.curve.setClipToView(True)
        self.curve.setSkipFiniteCheck(True)

        self.manual_band = SegmentBand(alpha=38)
        self.pred_band = SegmentBand(alpha=48)
        self.manual_markers = MarkerLayer(editable=True, tag_at_top=True)
        self.pred_markers = MarkerLayer(editable=False, tag_at_top=False)
        for item in (self.manual_band, self.pred_band, self.pred_markers, self.manual_markers):
            self.plot.addItem(item, ignoreBounds=True)
        self.manual_markers.markerMoved.connect(self._on_marker_moved)
        self.manual_markers.dragStarted.connect(lambda _i: self._push_undo())
        self.manual_markers.markerSelected.connect(self._on_marker_selected)
        self.manual_markers.markerMenu.connect(self._marker_menu)

        self.hover_line = pg.InfiniteLine(angle=90, movable=False,
                                          pen=pg.mkPen((230, 200, 80, 140), width=1, style=Qt.PenStyle.DashLine))
        self.cursor_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(theme.ACCENT, width=1.5),
                                           label="", labelOpts={"position": 0.9, "color": theme.ACCENT,
                                                                "fill": (16, 20, 26, 220)})
        for ln in (self.hover_line, self.cursor_line):
            ln.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.plot.addItem(ln, ignoreBounds=True)
        self.cursor_line.label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        self.y_scroll = QScrollBar(Qt.Orientation.Vertical)
        self.y_scroll.setRange(-10000, 10000)
        self.y_scroll.setToolTip("Pan the voltage axis (Shift + wheel over the trace)")
        self.y_scroll.valueChanged.connect(self._on_y_scroll)
        hl.addWidget(self.plot, 1)
        hl.addWidget(self.y_scroll)
        self.splitter.addWidget(main_box)

        self._mouse_proxy = pg.SignalProxy(self.plot.scene().sigMouseMoved, rateLimit=60, slot=self._on_mouse_moved)
        self.plot.scene().sigMouseClicked.connect(self._on_plot_clicked)
        self.plot.sigXRangeChanged.connect(self._on_xrange_changed)

        # spectrogram
        self.spec = pg.PlotWidget()
        theme.style_plot(self.spec)
        self.spec.setLabel("left", "Hz")
        self.spec.getPlotItem().getAxis("left").setWidth(56)
        self.spec.setMouseEnabled(x=False, y=False)
        self.spec.setMinimumHeight(70)
        self.spec.setXLink(self.plot)
        self.spec_img = pg.ImageItem()
        self.spec_img.setLookupTable(pg.colormap.get("viridis").getLookupTable())
        self.spec.addItem(self.spec_img)
        self.spec_msg = pg.TextItem("", color=theme.MUTED, anchor=(0.5, 0.5))
        self.spec.addItem(self.spec_msg, ignoreBounds=True)
        self.spec.setYRange(0, 25, padding=0)
        self.splitter.addWidget(self.spec)

        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setStretchFactor(2, 2)
        self.splitter.setSizes([110, 520, 190])

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.act_open = QAction("Open", self, shortcut=QKeySequence.StandardKey.Open, triggered=self.open_dialog)
        self.act_open.setToolTip("Open a recording (.D0x, .A0x, .csv)  Ctrl+O")
        self.act_save = QAction("Save .ANA", self, shortcut=QKeySequence.StandardKey.Save, triggered=self.save_ana)
        tb.addAction(self.act_open)
        tb.addAction(self.act_save)
        tb.addSeparator()
        self.act_prev_hour = QAction("‹ Hour", self, shortcut=QKeySequence("Ctrl+Left"), triggered=lambda: self.step_hour(-1))
        self.act_next_hour = QAction("Hour ›", self, shortcut=QKeySequence("Ctrl+Right"), triggered=lambda: self.step_hour(1))
        tb.addAction(self.act_prev_hour)
        self.hour_label = QLabel("–")
        self.hour_label.setMinimumWidth(70)
        self.hour_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tb.addWidget(self.hour_label)
        tb.addAction(self.act_next_hour)
        tb.addSeparator()
        tb.addWidget(QLabel("Y ±"))
        self.y_span = QDoubleSpinBox()
        self.y_span.setRange(0.01, 100.0)
        self.y_span.setDecimals(2)
        self.y_span.setSingleStep(0.25)
        self.y_span.setSuffix(" V")
        self.y_span.setValue(self.y_half)
        self.y_span.setToolTip("Half-height of the voltage window (Ctrl + wheel over the trace)")
        self.y_span.valueChanged.connect(self._on_y_span)
        tb.addWidget(self.y_span)
        self.act_fit_y = QAction("Fit Y", self, shortcut=QKeySequence("F"), triggered=self.fit_y)
        self.act_fit_y.setToolTip("Fit the voltage axis to the visible signal  (F)")
        tb.addAction(self.act_fit_y)
        tb.addSeparator()
        tb.addWidget(QLabel("Tracks"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Manual + predicted", "compare")
        self.mode_combo.addItem("Manual", "manual")
        self.mode_combo.addItem("Predicted", "pred")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        tb.addWidget(self.mode_combo)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.act_spec = QAction("Spectrogram", self, checkable=True, checked=True, triggered=self._toggle_spec)
        self.act_spec.setToolTip("Show the 0–25 Hz spectrogram of the visible window")
        tb.addAction(self.act_spec)

    def _build_statusbar(self):
        sb = self.statusBar()
        self.status_file = QLabel("No recording loaded")
        self.status_cursor = QLabel("")
        sb.addWidget(self.status_file, 1)
        sb.addPermanentWidget(self.status_cursor)

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction(self.act_open)
        m.addSeparator()
        m.addAction(QAction("Load annotation (.ANA)…", self, triggered=self.load_ana_dialog))
        m.addAction(QAction("Load predicted .ANA…", self, triggered=self.load_pred_dialog))
        m.addSeparator()
        m.addAction(self.act_save)
        m.addAction(QAction("Save .ANA as…", self, shortcut=QKeySequence("Ctrl+Shift+S"),
                            triggered=lambda: self.save_ana(ask=True)))
        m.addAction(QAction("Save predicted .ANA as…", self, triggered=self.save_pred_ana))
        m.addSeparator()
        m.addAction(QAction("Quit", self, shortcut=QKeySequence.StandardKey.Quit, triggered=self.close))

        e = mb.addMenu("&Edit")
        self.act_undo = QAction("Undo", self, shortcut=QKeySequence.StandardKey.Undo, triggered=self.undo)
        self.act_redo = QAction("Redo", self, shortcut=QKeySequence("Ctrl+Shift+Z"), triggered=self.redo)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        self.act_delete = QAction("Delete marker", self, triggered=self.delete_selected)
        self.act_delete.setShortcuts([QKeySequence(Qt.Key.Key_Delete), QKeySequence(Qt.Key.Key_Backspace)])
        for a in (self.act_undo, self.act_redo, self.act_delete):
            e.addAction(a)
        e.addSeparator()
        e.addAction(QAction("Accept predictions into manual track", self, triggered=self.accept_predictions))
        e.addAction(QAction("Clear predicted track", self, triggered=self.clear_predictions))
        e.addAction(QAction("Clear manual track…", self, triggered=self.clear_manual))
        e.addSeparator()
        e.addAction(QAction("Check annotation rules", self, triggered=self.show_rule_report))

        v = mb.addMenu("&View")
        v.addAction(self.act_fit_y)
        v.addAction(self.act_spec)
        v.addAction(self.dock.toggleViewAction())
        v.addSeparator()
        for txt, key, fn in [("Pan left", "Left", lambda: self.pan(-0.5)), ("Pan right", "Right", lambda: self.pan(0.5)),
                             ("Zoom in", "=", lambda: self.zoom(0.5)), ("Zoom out", "-", lambda: self.zoom(2.0)),
                             ("Previous marker", "Shift+Left", lambda: self.jump_marker(-1)),
                             ("Next marker", "Shift+Right", lambda: self.jump_marker(1))]:
            a = QAction(txt, self, shortcut=QKeySequence(key), triggered=fn)
            a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.splitter.addAction(a)
            v.addAction(a)
        v.addSeparator()
        v.addAction(QAction("Reset layout", self, triggered=self.reset_layout))

        o = mb.addMenu("&Options")
        g = QActionGroup(self)
        self.act_ins_cursor = QAction("Insert markers at click cursor", self, checkable=True, checked=self.insert_at_cursor)
        self.act_ins_mouse = QAction("Insert markers at mouse position", self, checkable=True, checked=not self.insert_at_cursor)
        for a in (self.act_ins_cursor, self.act_ins_mouse):
            g.addAction(a)
            o.addAction(a)
        self.act_ins_cursor.toggled.connect(self._on_insert_mode)
        o.addSeparator()
        self.act_stitch = QAction("Stitch hourly files into one trace", self, checkable=True, checked=self.stitch,
                                  toggled=self._on_stitch)
        o.addAction(self.act_stitch)
        o.addAction(QAction("Sampling rate…", self, triggered=self.set_sampling_rate))

        h = mb.addMenu("&Help")
        h.addAction(QAction("Keyboard shortcuts", self, shortcut=QKeySequence("F1"), triggered=self.show_shortcuts))

        for code in ANNOTATION_CODES:
            a = QAction(f"Insert {waveform_name(code)}", self, shortcut=QKeySequence(str(code)))
            a.triggered.connect(lambda _c=False, c=code: self.insert_marker(c))
            self.addAction(a)
        self.addActions([self.act_undo, self.act_redo, self.act_delete])

    def _build_dock(self):
        self.dock = QDockWidget("Workflow", self)
        self.dock.setObjectName("workflow_dock")
        self.dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable |
                              QDockWidget.DockWidgetFeature.DockWidgetFloatable |
                              QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.dock.setWidget(self.tabs)
        self.dock.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.tabs.addTab(self._annotate_tab(), "Annotate")
        self.tabs.addTab(self._scroll(self._train_tab()), "Train")
        self.tabs.addTab(self._scroll(self._predict_tab()), "Predict")

    @staticmethod
    def _scroll(w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.Shape.NoFrame)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sa.setWidget(w)
        return sa

    def _annotate_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(4)
        for i, code in enumerate(ANNOTATION_CODES):
            b = _button(f"{code}   {waveform_name(code)}", "wave", f"Insert {waveform_name(code)} at the cursor  (key {code})")
            b.setStyleSheet(f"QPushButton {{ border-left: 4px solid {waveform_color(code)}; }}")
            b.clicked.connect(lambda _c=False, c=code: self.insert_marker(c))
            grid.addWidget(b, i // 4, i % 4)
        lay.addLayout(grid)

        self.table_model = AnnotationTableModel()
        self.table = QTableView()
        self.table.setModel(self.table_model)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col in (0, 6):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.selectionModel().currentRowChanged.connect(self._on_table_row)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        lay.addWidget(self.table, 1)

        self.rules_label = QPushButton("")
        self.rules_label.setFlat(True)
        self.rules_label.setStyleSheet(f"text-align: left; color: {theme.WARNING}; border: none; padding: 2px;")
        self.rules_label.clicked.connect(self.show_rule_report)
        lay.addWidget(self.rules_label)

        row = QHBoxLayout()
        self.btn_undo = _button("Undo", tip="Ctrl+Z")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_delete = _button("Delete", tip="Delete the selected marker (Del)")
        self.btn_delete.clicked.connect(self.delete_selected)
        self.btn_accept = _button("Accept predictions", tip="Copy the predicted track into the manual track (undoable)")
        self.btn_accept.clicked.connect(self.accept_predictions)
        row.addWidget(self.btn_undo)
        row.addWidget(self.btn_delete)
        row.addWidget(self.btn_accept, 1)
        lay.addLayout(row)

        row2 = QHBoxLayout()
        b_load = _button("Load .ANA…")
        b_load.clicked.connect(self.load_ana_dialog)
        b_save = _button("Save .ANA", "primary", "Ctrl+S")
        b_save.clicked.connect(self.save_ana)
        row2.addWidget(b_load)
        row2.addWidget(b_save, 1)
        lay.addLayout(row2)
        return w

    def _train_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        g = QGroupBox("Data")
        f = QFormLayout(g)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.data_edit = QLineEdit(self.settings.value("train_dir", self.data_dir))
        self.data_edit.editingFinished.connect(self.refresh_dataset_summary)
        b = _button("Browse…")
        b.clicked.connect(self.browse_data_dir)
        r = QHBoxLayout(); r.addWidget(self.data_edit, 1); r.addWidget(b)
        f.addRow("Recordings", r)
        self.data_summary = _muted("")
        f.addRow("", self.data_summary)
        self.models_edit = QLineEdit(self.models_dir)
        self.models_edit.editingFinished.connect(self._on_models_dir_edited)
        b2 = _button("Browse…")
        b2.clicked.connect(self.browse_models_dir)
        r2 = QHBoxLayout(); r2.addWidget(self.models_edit, 1); r2.addWidget(b2)
        f.addRow("Save models to", r2)
        self.run_name = QLineEdit("rpadi")
        f.addRow("Run name", self.run_name)
        lay.addWidget(g)

        g2 = QGroupBox("Model")
        v2 = QVBoxLayout(g2)
        self.model_kind = QComboBox()
        self.model_kind.addItem("Context segmenter (recommended)", "segmenter")
        self.model_kind.addItem("DiscoEPG baseline (sliding windows)", "disco")
        self.model_kind.currentIndexChanged.connect(lambda i: self.model_stack.setCurrentIndex(i))
        v2.addWidget(self.model_kind)
        self.model_stack = QStackedWidget()
        self.model_stack.addWidget(self._segmenter_options())
        self.model_stack.addWidget(self._disco_options())
        v2.addWidget(self.model_stack)
        lay.addWidget(g2)

        row = QHBoxLayout()
        self.btn_train = _button("Start training", "primary")
        self.btn_train.clicked.connect(self.start_training)
        self.btn_stop_train = _button("Stop", "danger")
        self.btn_stop_train.setEnabled(False)
        self.btn_stop_train.clicked.connect(self.stop_training)
        row.addWidget(self.btn_train, 1)
        row.addWidget(self.btn_stop_train)
        lay.addLayout(row)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 1000)
        self.train_progress.setTextVisible(False)
        lay.addWidget(self.train_progress)
        self.train_status = _muted("Idle")
        lay.addWidget(self.train_status)

        self.loss_plot = pg.PlotWidget()
        theme.style_plot(self.loss_plot)
        self.loss_plot.setMinimumHeight(170)
        self.loss_plot.setLabel("bottom", "Epoch")
        self.loss_plot.addLegend(offset=(-8, 8), labelTextColor=theme.MUTED)
        self.curve_train = self.loss_plot.plot(pen=pg.mkPen(theme.ACCENT, width=2), name="train loss")
        self.curve_val = self.loss_plot.plot(pen=pg.mkPen(theme.SUCCESS, width=2), symbol="o", symbolSize=5,
                                             symbolBrush=theme.SUCCESS, name="validation")
        lay.addWidget(self.loss_plot)
        lay.addStretch(1)
        return w

    def _segmenter_options(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(0, 6, 0, 0)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        info = _muted("Frame-level model (0.25 s) with ±15 s local and 30 min recurrent context, decoded with the "
                      "EPG transition grammar and minimum bout lengths learned from your annotations.")
        f.addRow(info)
        self.seg_epochs = QSpinBox(); self.seg_epochs.setRange(1, 500); self.seg_epochs.setValue(40)
        self.seg_batch = QSpinBox(); self.seg_batch.setRange(1, 64); self.seg_batch.setValue(8)
        self.seg_crop = QDoubleSpinBox(); self.seg_crop.setRange(2, 60); self.seg_crop.setValue(15); self.seg_crop.setSuffix(" min")
        self.seg_lr = QDoubleSpinBox(); self.seg_lr.setDecimals(4); self.seg_lr.setRange(1e-4, 1e-2); self.seg_lr.setSingleStep(5e-4); self.seg_lr.setValue(2e-3)
        self.seg_split = QComboBox(); self.seg_split.addItem("Hold out whole recordings", "recording"); self.seg_split.addItem("Hold out a block of each recording", "block")
        self.seg_val = QDoubleSpinBox(); self.seg_val.setRange(0.05, 0.5); self.seg_val.setSingleStep(0.05); self.seg_val.setValue(0.2)
        self.seg_patience = QSpinBox(); self.seg_patience.setRange(0, 100); self.seg_patience.setValue(10)
        self.seg_width = QComboBox()
        for wv in (32, 48, 64, 96, 128):
            self.seg_width.addItem(str(wv), wv)
        self.seg_width.setCurrentIndex(2)
        self.seg_rare = QDoubleSpinBox(); self.seg_rare.setRange(0, 1); self.seg_rare.setSingleStep(0.1); self.seg_rare.setValue(0.5)
        self.seg_seed = QSpinBox(); self.seg_seed.setRange(0, 99999); self.seg_seed.setValue(42)
        r1 = QHBoxLayout(); r1.addWidget(self.seg_epochs); r1.addWidget(QLabel("Batch")); r1.addWidget(self.seg_batch)
        f.addRow("Epochs", r1)
        r2 = QHBoxLayout(); r2.addWidget(self.seg_crop); r2.addWidget(QLabel("LR")); r2.addWidget(self.seg_lr)
        f.addRow("Crop length", r2)
        f.addRow("Validation", self.seg_split)
        r3 = QHBoxLayout(); r3.addWidget(self.seg_val); r3.addWidget(QLabel("Patience")); r3.addWidget(self.seg_patience)
        f.addRow("Val fraction", r3)
        r4 = QHBoxLayout(); r4.addWidget(self.seg_width); r4.addWidget(QLabel("Rare-class crops")); r4.addWidget(self.seg_rare)
        f.addRow("Width", r4)
        f.addRow("Seed", self.seg_seed)
        return w

    def _disco_options(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(0, 6, 0, 0)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.addRow(_muted("Port of DiscoEPG (Dinh et al. 2025): independent 10.24 s windows, MinMax scaling, "
                        "stratified window split 70/20/10, Adam + NLL loss. Defaults match the reference configs."))
        self.disco_arch = QComboBox()
        for k in ("resnet", "cnn1d", "mlp", "cnn2d"):
            self.disco_arch.addItem(disco.ARCH_LABELS[k], k)
        self.disco_method = QComboBox()
        self.disco_arch.currentIndexChanged.connect(self._sync_disco_methods)
        self.disco_epochs = QSpinBox(); self.disco_epochs.setRange(1, 500); self.disco_epochs.setValue(50)
        self.disco_lr = QDoubleSpinBox(); self.disco_lr.setDecimals(5); self.disco_lr.setRange(1e-5, 1e-1); self.disco_lr.setSingleStep(1e-4); self.disco_lr.setValue(1e-4)
        self.disco_batch = QSpinBox(); self.disco_batch.setRange(8, 4096); self.disco_batch.setValue(256)
        self.disco_opt = QComboBox(); self.disco_opt.addItems(["Adam", "SGD"])
        self.disco_scale = QCheckBox("MinMax scale recording"); self.disco_scale.setChecked(True)
        self.disco_outlier = QCheckBox("Quantile outlier filter")
        self.disco_scope = QSpinBox(); self.disco_scope.setRange(1, 16); self.disco_scope.setValue(1)
        self.disco_scope.setToolTip("Test-time hop = 1024 / scope (reference default 1)")
        r = QHBoxLayout(); r.addWidget(self.disco_arch, 1); r.addWidget(self.disco_method, 1)
        f.addRow("Network / features", r)
        r2 = QHBoxLayout(); r2.addWidget(self.disco_epochs); r2.addWidget(QLabel("LR")); r2.addWidget(self.disco_lr)
        f.addRow("Epochs", r2)
        r3 = QHBoxLayout(); r3.addWidget(self.disco_batch); r3.addWidget(QLabel("Optimizer")); r3.addWidget(self.disco_opt)
        f.addRow("Batch", r3)
        f.addRow("", self.disco_scale)
        f.addRow("", self.disco_outlier)
        f.addRow("Scope", self.disco_scope)
        self._sync_disco_methods()
        return w

    def _sync_disco_methods(self):
        arch = self.disco_arch.currentData()
        self.disco_method.clear()
        for m in disco.VALID_COMBOS[arch]:
            self.disco_method.addItem(m, m)

    def _predict_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        g = QGroupBox("Model")
        v = QVBoxLayout(g)
        r = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_combo.setMinimumContentsLength(12)
        self.model_combo.currentIndexChanged.connect(self._on_model_selected)
        r.addWidget(self.model_combo, 1)
        b_ref = _button("Refresh")
        b_ref.clicked.connect(self.refresh_models)
        b_br = _button("Browse…", tip="Use any checkpoint, including pickled DiscoEPG models")
        b_br.clicked.connect(self.browse_checkpoint)
        r.addWidget(b_ref)
        r.addWidget(b_br)
        v.addLayout(r)
        self.model_info = _muted("No trained models found yet.")
        self.model_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.model_info)
        lay.addWidget(g)

        self.decoder_box = QGroupBox("Decoding")
        f = QFormLayout(self.decoder_box)
        self.dec_enabled = QCheckBox("Apply grammar and minimum bout lengths")
        self.dec_enabled.setChecked(True)
        self.dec_duration = QDoubleSpinBox(); self.dec_duration.setRange(0.1, 4.0); self.dec_duration.setSingleStep(0.25); self.dec_duration.setValue(1.0)
        self.dec_duration.setToolTip("Scales the minimum bout lengths learned from training data. Higher = fewer, longer bouts.")
        self.dec_prior = QDoubleSpinBox(); self.dec_prior.setRange(0.0, 1.0); self.dec_prior.setSingleStep(0.25); self.dec_prior.setValue(0.5)
        self.dec_prior.setToolTip("How strongly to correct for class frequency during training (0 = off).")
        self.dec_switch = QDoubleSpinBox(); self.dec_switch.setRange(0.0, 20.0); self.dec_switch.setSingleStep(1.0); self.dec_switch.setValue(0.0)
        self.dec_switch.setToolTip("Extra penalty per waveform change. Higher = fewer transitions.")
        f.addRow(self.dec_enabled)
        f.addRow("Min-duration scale", self.dec_duration)
        f.addRow("Prior correction", self.dec_prior)
        f.addRow("Switch penalty", self.dec_switch)
        b_reset = _button("Use calibrated values")
        b_reset.clicked.connect(self._reset_decoder_ui)
        f.addRow("", b_reset)
        lay.addWidget(self.decoder_box)

        self.btn_predict = _button("Predict current recording", "primary")
        self.btn_predict.clicked.connect(self.predict_current)
        self.btn_batch = _button("Predict a folder…", tip="Writes <name>_pred.ANA next to each recording")
        self.btn_batch.clicked.connect(self.predict_folder)
        self.btn_eval = _button("Evaluate against annotations…")
        self.btn_eval.clicked.connect(self.open_evaluation)
        self.btn_cancel = _button("Cancel", "danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_prediction)
        lay.addWidget(self.btn_predict)
        r2 = QHBoxLayout(); r2.addWidget(self.btn_batch, 1); r2.addWidget(self.btn_cancel)
        lay.addLayout(r2)
        lay.addWidget(self.btn_eval)
        self.pred_progress = QProgressBar()
        self.pred_progress.setRange(0, 1000)
        self.pred_progress.setTextVisible(False)
        lay.addWidget(self.pred_progress)
        self.pred_status = _muted("")
        lay.addWidget(self.pred_status)
        lay.addWidget(_hline())
        lay.addWidget(_muted("Log"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(140)
        lay.addWidget(self.log_view, 1)
        return w

    def _restore_window(self):
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            screen = QApplication.primaryScreen()
            if screen is not None:
                g = screen.availableGeometry()
                self.resize(max(1000, int(g.width() * 0.86)), max(640, int(g.height() * 0.86)))
        state = self.settings.value("window_state")
        if state is not None:
            self.restoreState(state)
        QTimer.singleShot(0, lambda: self.resizeDocks([self.dock], [max(340, int(self.width() * 0.28))],
                                                      Qt.Orientation.Horizontal) if state is None else None)

    def reset_layout(self):
        self.dock.setFloating(False)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.show()
        self.resizeDocks([self.dock], [max(340, int(self.width() * 0.28))], Qt.Orientation.Horizontal)
        h = max(400, self.splitter.height())
        self.splitter.setSizes([int(h * 0.13), int(h * 0.64), int(h * 0.23)])

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str):
        self.log_view.appendPlainText(msg)

    def has_signal(self) -> bool:
        return len(self.v) > 0

    def _update_enabled(self):
        has = self.has_signal()
        busy_pred = any(w.name in ("predict", "batch") for w in self.workers)
        self.act_save.setEnabled(has)
        self.act_prev_hour.setEnabled(has and self.hour_idx > 0 and len(self.hour_paths) > 1)
        self.act_next_hour.setEnabled(has and self.hour_idx + 1 < len(self.hour_paths))
        self.act_undo.setEnabled(bool(self.undo_stack))
        self.btn_undo.setEnabled(bool(self.undo_stack))
        self.act_redo.setEnabled(bool(self.redo_stack))
        self.btn_accept.setEnabled(bool(self.pred))
        self.btn_predict.setEnabled(has and self.model_combo.count() > 0 and not busy_pred)
        self.btn_batch.setEnabled(self.model_combo.count() > 0 and not busy_pred)
        self.btn_cancel.setEnabled(busy_pred)
        title = APP_NAME
        if self.file_path:
            title = f"{os.path.splitext(os.path.basename(self.file_path))[0]}{' •' if self.dirty else ''} — {APP_NAME}"
        self.setWindowTitle(title)

    def _set_dirty(self, dirty: bool = True):
        self.dirty = dirty
        self._update_enabled()

    def _start_worker(self, worker: TaskWorker):
        self.workers.add(worker)
        worker.finished.connect(lambda w=worker: self._worker_finished(w))
        worker.start()
        self._update_enabled()

    def _worker_finished(self, w: TaskWorker):
        self.workers.discard(w)
        w.deleteLater()
        self._update_enabled()

    # ------------------------------------------------------------------ loading
    def open_dialog(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open EPG recording", self.data_dir,
                                              "EPG recordings (*.D0* *.d0* *.A0* *.a0* *.csv *.txt *.dat);;All files (*)")
        if path:
            self.open_recording(path)

    def open_recording(self, path: str, keep_annotations: bool = False):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            paths, idx = hourly_sequence(path)
            if self.stitch and len(paths) > 1:
                v = read_signal_files(paths)
                hn = hour_number(paths[0])
                t0 = (hn - 1) * 3600.0 if hn else 0.0
            else:
                v = read_signal_file(path)
                hn = hour_number(path)
                t0 = (hn - 1) * 3600.0 if hn else 0.0
            if len(v) == 0:
                raise ValueError("The file contains no samples.")
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Could not open recording", f"{os.path.basename(path)}\n\n{exc}")
            return
        same_recording = keep_annotations and self.hour_paths and os.path.normcase(paths[0]) == os.path.normcase(self.hour_paths[0])
        self.file_path = path
        self.hour_paths, self.hour_idx = paths, idx
        self.v = v
        self.t0 = t0
        self.t = t0 + np.arange(len(v), dtype=np.float64) / self.fs
        self.t_end = float(self.t[-1]) + 1.0 / self.fs
        self.pred, self.pred_label = [], ""
        if not same_recording:
            self._load_matching_ana(path)
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.dirty = False
        self.data_dir = os.path.dirname(path)
        self.settings.setValue("data_dir", self.data_dir)

        tx, vx = envelope(self.t, self.v)
        self.overview_curve.setData(tx, vx)
        self.curve.setData(self.t, self.v)
        span = self.t_end - self.t0
        self.plot.setLimits(xMin=self.t0, xMax=self.t_end, minXRange=0.5, maxXRange=span)
        self.overview.setLimits(xMin=self.t0, xMax=self.t_end)
        self.overview.setXRange(self.t0, self.t_end, padding=0)
        self.region.setBounds([self.t0, self.t_end])
        self.plot.setXRange(self.t0, min(self.t_end, self.t0 + 300.0), padding=0)
        self.set_cursor(self.t0)
        self.fit_y(whole=True)
        self._update_hour_label()
        name = os.path.splitext(os.path.basename(path))[0]
        hours = f"{len(paths)} hourly files" if (self.stitch and len(paths) > 1) else os.path.basename(path)
        ana = f" · {os.path.basename(self.ana_path)}" if self.ana_path else " · no .ANA found"
        self.status_file.setText(f"{name} · {hours} · {len(v) / self.fs / 3600:.2f} h at {self.fs} Hz{ana}")
        self.refresh_tracks()
        QApplication.restoreOverrideCursor()
        self._update_enabled()
        self.plot.setFocus()

    def _load_matching_ana(self, path: str):
        folder = os.path.dirname(path) or "."
        base = os.path.splitext(os.path.basename(path))[0].lower()
        candidates = [folder, folder.rstrip("/\\") + "_ANA", os.path.join(os.path.dirname(folder), os.path.basename(folder) + "_ANA")]
        self.ana_path = ""
        for d in candidates:
            if not os.path.isdir(d):
                continue
            for fname in os.listdir(d):
                b, ext = os.path.splitext(fname)
                if ext.lower() == ".ana" and b.lower() == base:
                    try:
                        ana = read_ana(os.path.join(d, fname))
                    except Exception as exc:
                        self.log(f"Could not read {fname}: {exc}")
                        continue
                    if ana.points:
                        self.manual = ana.points
                        self.ana_path = os.path.join(d, fname)
                        self.ana_encoding, self.ana_end_code = ana.encoding, ana.end_code
                        return
        self.manual = [AnnotationPoint(1, round(self.t0, 2), float(self.v[0]) if len(self.v) else 0.0)]
        self.ana_encoding, self.ana_end_code = "utf-8", 12

    def load_ana_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load annotation", self.data_dir, "Stylet+ annotation (*.ANA *.ana);;All files (*)")
        if not path:
            return
        try:
            ana = read_ana(path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not read .ANA", str(exc))
            return
        if not ana.points:
            QMessageBox.warning(self, "Empty annotation", f"No rows could be read from\n{path}")
            return
        self._push_undo()
        self.manual = ana.points
        self.ana_path, self.ana_encoding, self.ana_end_code = path, ana.encoding, ana.end_code
        self._set_dirty(False)
        self.refresh_tracks()

    def load_pred_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load predicted annotation", self.data_dir, "Stylet+ annotation (*.ANA *.ana);;All files (*)")
        if not path:
            return
        try:
            ana = read_ana(path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not read .ANA", str(exc))
            return
        self.pred, self.pred_label = ana.points, os.path.basename(path)
        if self.view_mode == "manual":
            self.mode_combo.setCurrentIndex(0)
        self.refresh_tracks()

    def _end_time(self) -> float:
        ends = [p.time_sec for p in self.manual if p.is_end]
        signal_end = round(self.t_end, 2) if self.has_signal() else 0.0
        return max(ends + [signal_end])

    def save_ana(self, ask: bool = False) -> bool:
        if not self.has_signal() and not self.manual:
            return False
        path = self.ana_path
        if ask or not path:
            default = path or (os.path.splitext(self.hour_paths[0] if self.hour_paths else self.file_path)[0] + ".ANA")
            path, _ = QFileDialog.getSaveFileName(self, "Save annotation", default, "Stylet+ annotation (*.ANA)")
            if not path:
                return False
        try:
            write_ana(path, self.manual, self._end_time(), self.ana_encoding, self.ana_end_code)
        except Exception as exc:
            QMessageBox.critical(self, "Could not save", str(exc))
            return False
        self.ana_path = path
        self.statusBar().showMessage(f"Saved {os.path.basename(path)}", 4000)
        self._set_dirty(False)
        self.refresh_dataset_summary()
        return True

    def save_pred_ana(self):
        if not self.pred:
            QMessageBox.information(self, "No predictions", "Run a prediction or load a predicted .ANA first.")
            return
        base = os.path.splitext(self.hour_paths[0] if self.hour_paths else self.file_path)[0]
        path, _ = QFileDialog.getSaveFileName(self, "Save predicted annotation", base + "_pred.ANA", "Stylet+ annotation (*.ANA)")
        if path:
            end = max([p.time_sec for p in self.pred if p.is_end] + [round(self.t_end, 2)])
            write_ana(path, self.pred, end)

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved annotation", "Save changes to the annotation first?",
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                 QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            return self.save_ana()
        return r == QMessageBox.StandardButton.Discard

    def step_hour(self, delta: int):
        if not self.hour_paths:
            return
        new = int(np.clip(self.hour_idx + delta, 0, len(self.hour_paths) - 1))
        if new == self.hour_idx:
            return
        if self.stitch and len(self.hour_paths) > 1:
            self.hour_idx = new
            start = self.t0 + new * 3600.0
            width = min(3600.0, self.plot.viewRange()[0][1] - self.plot.viewRange()[0][0])
            self.plot.setXRange(start, min(self.t_end, start + width), padding=0)
            self._update_hour_label()
        else:
            self.open_recording(self.hour_paths[new], keep_annotations=True)

    def _update_hour_label(self):
        n = len(self.hour_paths)
        self.hour_label.setText(f"Hour {self.hour_idx + 1}/{n}" if n > 1 else ("1 file" if n else "–"))
        self._update_enabled()

    # ------------------------------------------------------------------ view
    def _on_region_changed(self):
        lo, hi = self.region.getRegion()
        self.plot.blockSignals(True)
        self.plot.setXRange(lo, hi, padding=0)
        self.plot.blockSignals(False)
        self._after_view_change(lo, hi)

    def _on_xrange_changed(self, _vb, rng):
        lo, hi = float(rng[0]), float(rng[1])
        self.region.blockSignals(True)
        self.region.setRegion([max(self.t0, lo), min(self.t_end, hi)] if self.has_signal() else [lo, hi])
        self.region.blockSignals(False)
        self._after_view_change(lo, hi)

    def _after_view_change(self, lo: float, hi: float):
        if self.stitch and len(self.hour_paths) > 1:
            h = int(np.clip(((lo + hi) / 2 - self.t0) // 3600, 0, len(self.hour_paths) - 1))
            if h != self.hour_idx:
                self.hour_idx = h
                self._update_hour_label()
        if self.act_spec.isChecked():
            self._spec_timer.start()

    def _on_overview_clicked(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton or not self.has_signal():
            return
        x = self.overview.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
        lo, hi = self.region.getRegion()
        if lo <= x <= hi and not ev.double():
            return
        w = hi - lo
        new_lo = float(np.clip(x - w / 2, self.t0, max(self.t0, self.t_end - w)))
        self.plot.setXRange(new_lo, new_lo + w, padding=0)
        ev.accept()

    def pan(self, frac: float):
        lo, hi = self.plot.viewRange()[0]
        d = (hi - lo) * frac
        self.plot.setXRange(lo + d, hi + d, padding=0)

    def zoom(self, factor: float):
        lo, hi = self.plot.viewRange()[0]
        c = self.cursor_t if lo <= self.cursor_t <= hi else (lo + hi) / 2
        w = (hi - lo) * factor
        self.plot.setXRange(c - (c - lo) * factor, c - (c - lo) * factor + w, padding=0)

    def jump_marker(self, direction: int):
        times = [p.time_sec for p in self.manual if not p.is_end]
        if not times:
            return
        t = np.array(times)
        lo, hi = self.plot.viewRange()[0]
        ref = self.cursor_t if lo <= self.cursor_t <= hi else (lo if direction > 0 else hi)
        if direction > 0:
            i = int(np.searchsorted(t, ref + 1e-3, side="right"))
        else:
            i = int(np.searchsorted(t, ref - 1e-3)) - 1
        if 0 <= i < len(t):
            self.center_on(float(t[i]))
            self.set_cursor(float(t[i]))

    def center_on(self, t: float):
        lo, hi = self.plot.viewRange()[0]
        if lo + 0.1 * (hi - lo) <= t <= hi - 0.1 * (hi - lo):
            return
        w = hi - lo
        self.plot.setXRange(t - 0.3 * w, t + 0.7 * w, padding=0)

    def set_cursor(self, t: float):
        self.cursor_t = float(t)
        self.cursor_line.setPos(t)
        self.cursor_line.label.setText(f"{t:.2f} s")
        self._update_cursor_status()

    def _apply_y(self):
        lo, hi = self.y_center - self.y_half, self.y_center + self.y_half
        self.plot.setYRange(lo, hi, padding=0)
        self.overview.setYRange(lo, hi, padding=0.02)
        self.y_scroll.blockSignals(True)
        self.y_scroll.setPageStep(max(10, int(self.y_half * 200)))
        self.y_scroll.setValue(int(np.clip(-self.y_center * 100, -10000, 10000)))
        self.y_scroll.blockSignals(False)
        self.y_span.blockSignals(True)
        self.y_span.setValue(self.y_half)
        self.y_span.blockSignals(False)

    def _on_y_span(self, val: float):
        self.y_half = float(val)
        self._apply_y()

    def _on_y_scroll(self, val: int):
        self.y_center = -val / 100.0
        self._apply_y()

    def fit_y(self, whole: bool = False):
        if not self.has_signal():
            return
        if whole:
            seg = self.v
        else:
            lo, hi = self.plot.viewRange()[0]
            a = int(np.clip((lo - self.t0) * self.fs, 0, len(self.v) - 1))
            b = int(np.clip((hi - self.t0) * self.fs, a + 1, len(self.v)))
            seg = self.v[a:b]
        seg = seg[:: max(1, len(seg) // 200000)]
        p1, p99 = np.percentile(seg, [0.5, 99.5])
        self.y_center = float((p1 + p99) / 2)
        self.y_half = float(max((p99 - p1) / 2 * 1.15, 0.02))
        self._apply_y()

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj is self.plot.viewport() and ev.type() == QEvent.Type.Wheel:
            mods = ev.modifiers()
            dy = ev.angleDelta().y() or ev.angleDelta().x()
            if mods & Qt.KeyboardModifier.ShiftModifier and dy:
                self.y_center += (dy / 120.0) * self.y_half * 0.2
                self._apply_y()
                return True
            if mods & Qt.KeyboardModifier.ControlModifier and dy:
                self.y_half = float(np.clip(self.y_half * (0.85 if dy > 0 else 1 / 0.85), 0.01, 100))
                self._apply_y()
                return True
        return super().eventFilter(obj, ev)

    def _on_mouse_moved(self, evt):
        if not self.has_signal():
            return
        pos = evt[0]
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        x = self.plot.getPlotItem().vb.mapSceneToView(pos).x()
        self.hover_t = float(np.clip(x, self.t0, self.t_end))
        self.hover_line.setPos(self.hover_t)
        self._update_cursor_status()

    def _on_plot_clicked(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton or ev.isAccepted() or not self.has_signal():
            return
        if not self.plot.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = self.plot.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
        self.set_cursor(float(np.clip(x, self.t0, self.t_end)))
        self.manual_markers.set_selected(-1)
        self.plot.setFocus()

    def _state_at(self, pts: List[AnnotationPoint], t: float) -> str:
        if not pts:
            return "–"
        times = [p.time_sec for p in pts]
        i = int(np.searchsorted(times, t + 1e-6, side="right")) - 1
        return waveform_name(pts[i].code) if i >= 0 and not pts[i].is_end else "–"

    def _update_cursor_status(self):
        if not self.has_signal():
            return
        t = self.hover_t
        i = int(np.clip(round((t - self.t0) * self.fs), 0, len(self.v) - 1))
        parts = [f"cursor {self.cursor_t:.2f} s", f"mouse {t:.2f} s", f"{self.v[i]:+.3f} V", f"manual {self._state_at(self.manual, t)}"]
        if self.pred:
            parts.append(f"predicted {self._state_at(self.pred, t)}")
        self.status_cursor.setText("   ·   ".join(parts))

    def _toggle_spec(self, on: bool):
        self.spec.setVisible(on)
        if on:
            self.update_spectrogram()

    def update_spectrogram(self):
        if not self.has_signal() or not self.spec.isVisible():
            return
        lo, hi = self.plot.viewRange()[0]
        lo, hi = max(lo, self.t0), min(hi, self.t_end)
        if hi - lo > SPEC_MAX_SEC:
            self.spec_img.clear()
            self.spec_msg.setText(f"Zoom to {SPEC_MAX_SEC / 60:.0f} min or less to compute the spectrogram")
            self.spec_msg.setPos((lo + hi) / 2, 12.5)
            return
        self.spec_msg.setText("")
        a = int((lo - self.t0) * self.fs)
        b = int((hi - self.t0) * self.fs)
        seg = self.v[a:b].astype(np.float64)
        if len(seg) < 128:
            return
        seg = seg - seg.mean()
        nper = int(np.clip(len(seg) // 150, 128, 512))
        f, ts, sxx = sp_signal.spectrogram(seg, fs=self.fs, nperseg=nper, noverlap=int(nper * 0.8), nfft=max(512, nper))
        keep = f <= 25.0
        db = 10 * np.log10(np.maximum(sxx[keep], 1e-12))
        vmin, vmax = np.percentile(db, [5, 99.5])
        self.spec_img.setImage(db.T, autoLevels=False, levels=(vmin, max(vmax, vmin + 1)))
        t_first = lo + ts[0] - (ts[1] - ts[0]) / 2 if len(ts) > 1 else lo
        width = (ts[-1] - ts[0]) + (ts[1] - ts[0]) if len(ts) > 1 else hi - lo
        self.spec_img.setRect(t_first, 0.0, width, float(f[keep][-1]))

    def _on_mode_changed(self):
        self.view_mode = self.mode_combo.currentData()
        self.refresh_tracks()

    # ------------------------------------------------------------------ tracks
    def refresh_tracks(self):
        self.manual.sort(key=lambda p: p.time_sec)
        self.pred.sort(key=lambda p: p.time_sec)
        end = self._end_time() if self.has_signal() else 0.0
        show_m = self.view_mode in ("compare", "manual")
        show_p = self.view_mode in ("compare", "pred") and bool(self.pred)
        split = show_m and show_p
        self.manual_band.set_y_frac((0.5, 1.0) if split else (0.0, 1.0))
        self.pred_band.set_y_frac((0.0, 0.5) if split else (0.0, 1.0))
        self.manual_band.set_points(self.manual if show_m else [], end)
        self.pred_band.set_points(self.pred if show_p else [], end)
        visible_manual = [i for i, p in enumerate(self.manual) if not p.is_end]
        self._marker_map = visible_manual if show_m else []
        self.manual_markers.set_points([self.manual[i] for i in self._marker_map])
        self.pred_markers.set_points([p for p in self.pred if not p.is_end] if show_p else [])
        self.overview_band.set_points(self.manual if self.view_mode != "pred" else self.pred, end)

        issues = {}
        for viol in check_rules(self.manual):
            issues.setdefault(viol.row, []).append(viol.message)
        self._issues = issues
        n_issue = sum(len(v) for v in issues.values())
        show_rules = bool(n_issue) and len(self.manual) > 1
        self.rules_label.setText(f"{n_issue} annotation rule issue{'s' if n_issue != 1 else ''} — show" if show_rules else "")
        self.rules_label.setVisible(show_rules)
        table_pts = self.pred if self.view_mode == "pred" else self.manual
        self.table_model.set_data(table_pts, self.pred if self.view_mode != "pred" else [], end,
                                  issues if self.view_mode != "pred" else {})
        self.table.setColumnHidden(4, not self.pred or self.view_mode == "pred")
        self.table.setColumnHidden(5, not self.pred or self.view_mode == "pred")
        self._update_cursor_status()
        self._update_enabled()

    def _push_undo(self):
        self.undo_stack.append([p.copy() for p in self.manual])
        if len(self.undo_stack) > UNDO_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self._update_enabled()

    def undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append([p.copy() for p in self.manual])
        self.manual = self.undo_stack.pop()
        self._set_dirty(True)
        self.refresh_tracks()

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append([p.copy() for p in self.manual])
        self.manual = self.redo_stack.pop()
        self._set_dirty(True)
        self.refresh_tracks()

    def insert_marker(self, code: int):
        if not self.has_signal():
            return
        t = round(self.cursor_t if self.insert_at_cursor else self.hover_t, 2)
        if not (self.t0 <= t <= self.t_end):
            return
        self._push_undo()
        existing = next((p for p in self.manual if abs(p.time_sec - t) < 0.05 and not p.is_end), None)
        if existing is not None:
            existing.code = code
        else:
            i = int(np.clip(round((t - self.t0) * self.fs), 0, len(self.v) - 1))
            self.manual.append(AnnotationPoint(code, t, float(self.v[i])))
        ends = [p for p in self.manual if p.is_end]
        self.manual = merge_consecutive([p for p in self.manual if not p.is_end]) + ends
        self._set_dirty(True)
        self.refresh_tracks()
        self._select_manual_at(t)

    def _select_manual_at(self, t: float):
        for mi, idx in enumerate(self._marker_map):
            if abs(self.manual[idx].time_sec - t) < 0.006:
                self.manual_markers.set_selected(mi)
                self._select_table_row(idx)
                return

    def _selected_manual_index(self) -> int:
        mi = self.manual_markers.selected
        if 0 <= mi < len(self._marker_map):
            return self._marker_map[mi]
        if self.view_mode != "pred":
            row = self.table.currentIndex().row()
            if 0 <= row < len(self.manual):
                return row
        return -1

    def delete_selected(self):
        idx = self._selected_manual_index()
        if idx < 0 or self.manual[idx].is_end:
            return
        self._push_undo()
        del self.manual[idx]
        self.manual_markers.set_selected(-1)
        self._set_dirty(True)
        self.refresh_tracks()

    def _set_code(self, idx: int, code: int):
        if not (0 <= idx < len(self.manual)):
            return
        self._push_undo()
        self.manual[idx].code = code
        ends = [p for p in self.manual if p.is_end]
        self.manual = merge_consecutive([p for p in self.manual if not p.is_end]) + ends
        self._set_dirty(True)
        self.refresh_tracks()

    def _on_marker_moved(self, mi: int, t: float, finished: bool):
        if not (0 <= mi < len(self._marker_map)):
            return
        idx = self._marker_map[mi]
        p = self.manual[idx]
        p.time_sec = t
        i = int(np.clip(round((t - self.t0) * self.fs), 0, len(self.v) - 1))
        p.voltage = float(self.v[i])
        self.manual_band.set_points(self.manual if self.view_mode != "pred" else [], self._end_time())
        self.status_cursor.setText(f"moving {waveform_name(p.code)} to {t:.2f} s")
        if finished:
            self._set_dirty(True)
            self.refresh_tracks()
            self._select_table_row(idx)

    def _on_marker_selected(self, mi: int):
        if 0 <= mi < len(self._marker_map):
            self._select_table_row(self._marker_map[mi])

    def _select_table_row(self, row: int):
        if self.view_mode == "pred" or not (0 <= row < self.table_model.rowCount()):
            return
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.scrollTo(self.table_model.index(row, 0))
        self.table.blockSignals(False)

    def _on_table_row(self, current, _prev):
        row = current.row()
        pts = self.pred if self.view_mode == "pred" else self.manual
        if not (0 <= row < len(pts)):
            return
        t = pts[row].time_sec
        self.center_on(t)
        self.set_cursor(t)
        if self.view_mode != "pred" and row in self._marker_map:
            self.manual_markers.set_selected(self._marker_map.index(row))

    def _code_menu(self, menu: QMenu, idx: int):
        sub = menu.addMenu("Change to")
        for code in ANNOTATION_CODES:
            a = sub.addAction(f"{code}  {waveform_name(code)}")
            a.triggered.connect(lambda _c=False, c=code, i=idx: self._set_code(i, c))
        menu.addAction("Delete marker", lambda i=idx: (self.manual_markers.set_selected(-1), self._delete_index(i)))

    def _delete_index(self, idx: int):
        if 0 <= idx < len(self.manual) and not self.manual[idx].is_end:
            self._push_undo()
            del self.manual[idx]
            self._set_dirty(True)
            self.refresh_tracks()

    def _marker_menu(self, mi: int, screen_pos):
        if not (0 <= mi < len(self._marker_map)):
            return
        menu = QMenu(self)
        self._code_menu(menu, self._marker_map[mi])
        menu.exec(screen_pos)

    def _table_menu(self, pos):
        if self.view_mode == "pred":
            return
        row = self.table.indexAt(pos).row()
        if not (0 <= row < len(self.manual)) or self.manual[row].is_end:
            return
        menu = QMenu(self)
        self._code_menu(menu, row)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def accept_predictions(self):
        if not self.pred:
            return
        body = [p.copy() for p in self.pred if not p.is_end]
        if not body:
            return
        lo, hi = body[0].time_sec, self.t_end
        self._push_undo()
        keep = [p for p in self.manual if not p.is_end and (p.time_sec < lo or p.time_sec >= hi)]
        ends = [p for p in self.manual if p.is_end]
        self.manual = merge_consecutive(keep + body) + ends
        self._set_dirty(True)
        self.mode_combo.setCurrentIndex(1)
        self.refresh_tracks()
        self.statusBar().showMessage(f"Copied {len(body)} predicted markers into the manual track (Ctrl+Z to undo)", 6000)

    def clear_predictions(self):
        self.pred, self.pred_label = [], ""
        self.refresh_tracks()

    def clear_manual(self):
        if QMessageBox.question(self, "Clear manual track", "Remove all manual markers? (Ctrl+Z undoes this)") != QMessageBox.StandardButton.Yes:
            return
        self._push_undo()
        self.manual = [AnnotationPoint(1, round(self.t0, 2), float(self.v[0]) if self.has_signal() else 0.0)]
        self._set_dirty(True)
        self.refresh_tracks()

    def show_rule_report(self):
        viols = check_rules(self.manual)
        if not viols:
            QMessageBox.information(self, "Annotation rules", "No issues found against the DiscoEPG annotation guidelines.")
            return
        lines = [f"Row {v.row + 1} ({self.manual[v.row].time_sec:.2f} s): {v.message}" for v in viols[:60]]
        more = f"\n… and {len(viols) - 60} more" if len(viols) > 60 else ""
        box = QMessageBox(self)
        box.setWindowTitle("Annotation rules")
        box.setText(f"{len(viols)} issue(s) found. Rows are marked with ! in the table.")
        box.setInformativeText("Guidelines:\n" + "\n".join(f"• {g}" for g in GUIDELINES))
        box.setDetailedText("\n".join(lines) + more)
        box.exec()
        first = viols[0].row
        self.tabs.setCurrentIndex(0)
        self._select_table_row(first)
        self.center_on(self.manual[first].time_sec)
        self.set_cursor(self.manual[first].time_sec)

    # ------------------------------------------------------------------ options
    def _on_insert_mode(self, at_cursor: bool):
        self.insert_at_cursor = at_cursor
        self.settings.setValue("insert_at_cursor", at_cursor)

    def _on_stitch(self, on: bool):
        self.stitch = on
        self.settings.setValue("stitch", on)
        if self.file_path:
            self.open_recording(self.file_path, keep_annotations=True)

    def set_sampling_rate(self):
        from PyQt6.QtWidgets import QInputDialog
        val, ok = QInputDialog.getInt(self, "Sampling rate", "Recording sampling rate (Hz).\n"
                                      "Both model families expect 100 Hz.", self.fs, 1, 20000)
        if ok and val != self.fs:
            self.fs = val
            self.settings.setValue("fs", val)
            if self.file_path:
                self.open_recording(self.file_path, keep_annotations=True)

    def show_shortcuts(self):
        rows = [("1 – 8", "Insert waveform marker (Stylet+ codes: 1 NP, 2 C, 3 E1e, 4 E1, 5 E2, 6 F, 7 G, 8 pd)"),
                ("Click", "Place the cursor"), ("Drag marker", "Move a transition"), ("Right-click marker", "Change code / delete"),
                ("Del", "Delete selected marker"), ("Ctrl+Z / Ctrl+Shift+Z", "Undo / redo"),
                ("Wheel", "Zoom time"), ("Shift+wheel", "Pan voltage"), ("Ctrl+wheel", "Zoom voltage"),
                ("← / →", "Pan half a window"), ("Shift+← / →", "Previous / next marker"), ("= / -", "Zoom in / out"),
                ("F", "Fit voltage axis"), ("Ctrl+← / →", "Previous / next hour"), ("Ctrl+S", "Save .ANA")]
        html = "<table cellspacing='6'>" + "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in rows) + "</table>"
        QMessageBox.information(self, "Keyboard shortcuts", html)

    # ------------------------------------------------------------------ training
    def browse_data_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with recordings and .ANA files", self.data_edit.text())
        if d:
            self.data_edit.setText(d)
            self.refresh_dataset_summary()

    def browse_models_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for trained models", self.models_edit.text())
        if d:
            self.models_edit.setText(d)
            self._on_models_dir_edited()

    def _on_models_dir_edited(self):
        self.models_dir = self.models_edit.text().strip()
        self.settings.setValue("models_dir", self.models_dir)
        self.refresh_models()

    def refresh_dataset_summary(self):
        folder = self.data_edit.text().strip()
        self.settings.setValue("train_dir", folder)
        recs = discover_recordings(folder)
        if not recs:
            self.data_summary.setText("No recordings with matching .ANA files found.")
            return
        hours = 0.0
        for r in recs:
            try:
                hours += sum(max(0, os.path.getsize(p) - 64) for p in r.signal_paths) / 4 / self.fs / 3600
            except OSError:
                pass
        names = ", ".join(r.name for r in recs[:3]) + (", …" if len(recs) > 3 else "")
        self.data_summary.setText(f"{len(recs)} annotated recordings, ≈{hours:.1f} h  ({names})")

    def start_training(self):
        folder = self.data_edit.text().strip()
        out_dir = self.models_edit.text().strip() or self.models_dir
        recs = discover_recordings(folder)
        if not recs:
            QMessageBox.warning(self, "No training data", f"No recordings with matching .ANA files were found in\n{folder}")
            return
        if self.fs != 100:
            QMessageBox.warning(self, "Sampling rate", "Models expect 100 Hz recordings.")
            return
        os.makedirs(out_dir, exist_ok=True)
        name = self.run_name.text().strip() or "epg"
        kind = self.model_kind.currentData()
        if kind == "segmenter":
            from .training import SegTrainConfig, train_segmenter
            from .segmenter import SegmenterConfig
            cfg = SegTrainConfig(epochs=self.seg_epochs.value(), batch_size=self.seg_batch.value(),
                                 crop_sec=self.seg_crop.value() * 60, lr=self.seg_lr.value(),
                                 split_mode=self.seg_split.currentData(), val_fraction=self.seg_val.value(),
                                 patience=self.seg_patience.value(), rare_sampling=self.seg_rare.value(),
                                 seed=self.seg_seed.value(), model=asdict(SegmenterConfig(width=self.seg_width.currentData())))

            def job(task: TaskWorker):
                return train_segmenter(recs, cfg, out_dir, name, progress=task.report, should_stop=task.stopped,
                                       on_epoch=task.epoch, log=task.log)
        else:
            cfg = disco.DiscoConfig(arch=self.disco_arch.currentData(), method=self.disco_method.currentData(),
                                    n_epochs=self.disco_epochs.value(), lr=self.disco_lr.value(),
                                    batch_size=self.disco_batch.value(), optimizer=self.disco_opt.currentText(),
                                    scale=self.disco_scale.isChecked(), outlier_filter=self.disco_outlier.isChecked(),
                                    scope=self.disco_scope.value())

            def job(task: TaskWorker):
                def on_epoch(r):
                    task.epoch({"epoch": r["epoch"], "train_loss": r["train_loss"], "score": r["val_acc"]})
                return disco.train_disco_run(recs, cfg, out_dir, name, progress=task.report, should_stop=task.stopped,
                                             on_epoch=on_epoch, log=task.log)

        self._train_history = []
        self.curve_train.setData([], [])
        self.curve_val.setData([], [])
        self.log(f"Training {self.model_kind.currentText()} on {len(recs)} recordings…")
        w = TaskWorker(job, "train", self)
        w.progress.connect(lambda m, f: (self.train_status.setText(m), self.train_progress.setValue(int(f * 1000))))
        w.message.connect(self.log)
        w.epoch_done.connect(self._on_train_epoch)
        w.done.connect(self._on_train_done)
        w.failed.connect(lambda e: (self.train_status.setText("Training failed"),
                                    QMessageBox.critical(self, "Training failed", e)))
        w.cancelled.connect(lambda: self.train_status.setText("Training stopped"))
        w.finished.connect(lambda: (self.btn_train.setEnabled(True), self.btn_stop_train.setEnabled(False)))
        self.btn_train.setEnabled(False)
        self.btn_stop_train.setEnabled(True)
        self._train_worker = w
        self._start_worker(w)

    def stop_training(self):
        w = getattr(self, "_train_worker", None)
        if w is not None and w.isRunning():
            w.stop()
            self.train_status.setText("Stopping after the current step…")

    def _on_train_epoch(self, row: dict):
        self._train_history.append(row)
        ep = [r["epoch"] for r in self._train_history]
        self.curve_train.setData(ep, [r["train_loss"] for r in self._train_history])
        self.curve_val.setData(ep, [r["score"] for r in self._train_history])

    def _on_train_done(self, result):
        path, summary = result
        self.train_progress.setValue(1000)
        vm = summary.get("val_metrics") or {}
        if vm:
            msg = (f"Done — best epoch {summary.get('best_epoch')}: val overlap {vm.get('overlap_rate', 0) * 100:.1f}%, "
                   f"macro F1 {vm.get('macro_f1', 0) * 100:.1f}%, event F1@50 {vm.get('event_f1_50', 0) * 100:.1f}%")
        else:
            ts = summary.get("test_score", {})
            msg = f"Done — test windows: accuracy {ts.get('accuracy', '?')}%, macro F1 {ts.get('f1', '?')}%"
        self.train_status.setText(msg)
        self.log(msg + f"\nSaved to {summary.get('run_dir')}")
        self.refresh_models(select=path)

    # ------------------------------------------------------------------ prediction
    def refresh_models(self, select: Optional[str] = None):
        from .inference import list_runs
        current = select or self.model_combo.currentData()
        extra = [self.model_combo.itemData(i) for i in range(self.model_combo.count())
                 if self.model_combo.itemData(i) and self.model_combo.itemText(i).startswith("File: ")]
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self._model_infos = {}
        for info in list_runs(self.models_edit.text().strip() if hasattr(self, "models_edit") else self.models_dir):
            self.model_combo.addItem(info.title, info.path)
            self._model_infos[info.path] = info
        for p in extra:
            self.model_combo.addItem("File: " + os.path.basename(p), p)
        idx = self.model_combo.findData(current) if current else -1
        self.model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.model_combo.blockSignals(False)
        self._on_model_selected()
        self._update_enabled()

    def browse_checkpoint(self):
        path, _ = QFileDialog.getOpenFileName(self, "Model checkpoint", self.models_dir, "PyTorch checkpoint (*.pt *.pth *.json);;All files (*)")
        if path:
            self.model_combo.addItem("File: " + os.path.basename(path), path)
            self.model_combo.setCurrentIndex(self.model_combo.count() - 1)

    def _on_model_selected(self, *_):
        path = self.model_combo.currentData()
        if not path:
            self.model_info.setText("No trained models found yet. Train one in the Train tab, or browse for a checkpoint.")
            self.decoder_box.setVisible(False)
            return
        info = getattr(self, "_model_infos", {}).get(path)
        if info is None:
            from .inference import peek_kind
            kind = peek_kind(path)
            short = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"
            self.model_info.setText(f"{short}\n{'Context segmenter' if kind == 'segmenter' else 'DiscoEPG model'}")
        else:
            kind = info.kind
            self.model_info.setText(info.details)
        self.decoder_box.setVisible(kind == "segmenter")
        if kind == "segmenter":
            self._reset_decoder_ui()

    def _reset_decoder_ui(self):
        path = self.model_combo.currentData()
        dec = DecoderConfig()
        try:
            import json
            with open(os.path.join(os.path.dirname(path), "training_config.json"), encoding="utf-8") as f:
                d = json.load(f).get("decoder_config", {})
            dec = DecoderConfig(**{k: v for k, v in d.items() if k in DecoderConfig.__dataclass_fields__})
        except Exception:
            pass
        self.dec_enabled.setChecked(dec.enabled)
        self.dec_duration.setValue(dec.duration_scale)
        self.dec_prior.setValue(dec.prior_weight)
        self.dec_switch.setValue(dec.switch_penalty)

    def _decoder_from_ui(self) -> DecoderConfig:
        return DecoderConfig(enabled=self.dec_enabled.isChecked(), duration_scale=self.dec_duration.value(),
                             prior_weight=self.dec_prior.value(), switch_penalty=self.dec_switch.value())

    def get_predictor(self, path: str):
        from .inference import load_predictor
        if self._predictor is None or self._predictor_path != path:
            self._predictor = load_predictor(path)
            self._predictor_path = path
        return self._predictor

    def predict_current(self):
        path = self.model_combo.currentData()
        if not path or not self.has_signal():
            return
        voltage, t0 = self.v.copy(), self.t0
        decoder = self._decoder_from_ui()

        def job(task: TaskWorker):
            task.report("Loading model…", 0.02)
            pred = self.get_predictor(path)
            task.report("Predicting…", 0.05)
            prog = lambda f: task.report("Predicting…", 0.05 + 0.95 * f)
            if pred.kind == "segmenter":
                dense = pred.predict_dense(voltage, prog, task.stopped, decoder=decoder)
            else:
                dense = pred.predict_dense(voltage, prog, task.stopped)
            return dense, pred.label()

        w = TaskWorker(job, "predict", self)
        w.progress.connect(lambda m, f: (self.pred_status.setText(m), self.pred_progress.setValue(int(f * 1000))))
        w.done.connect(lambda r: self._on_predicted(*r, voltage=voltage, t0=t0))
        w.failed.connect(lambda e: (self.pred_status.setText("Prediction failed"), QMessageBox.critical(self, "Prediction failed", e)))
        w.cancelled.connect(lambda: self.pred_status.setText("Cancelled"))
        self._pred_worker = w
        self._start_worker(w)

    def _on_predicted(self, dense: np.ndarray, label: str, voltage: np.ndarray, t0: float):
        self.pred = dense_to_points(dense, voltage, fs=self.fs, t0=t0)
        self.pred_label = label
        self.pred_progress.setValue(1000)
        n = len(self.pred) - 1
        msg = f"{n} transitions predicted"
        manual_dense = points_to_dense(self.manual, len(voltage), self.fs, t0)
        if (manual_dense >= 0).mean() > 0.5 and len(self.manual) > 2:
            m = evaluate(dense, manual_dense, fs=self.fs)
            msg += (f"\nAgreement with manual track: overlap {m['overlap_rate'] * 100:.1f}%, "
                    f"macro F1 {m['macro_f1'] * 100:.1f}%, event F1@50 {m['event_f1_50'] * 100:.1f}%")
        self.pred_status.setText(msg)
        self.log(f"[{label}] " + msg.replace("\n", " — "))
        if self.view_mode == "manual":
            self.mode_combo.setCurrentIndex(0)
        self.refresh_tracks()

    def predict_folder(self):
        path = self.model_combo.currentData()
        if not path:
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder of recordings to predict", self.data_dir)
        if not folder:
            return
        recs = discover_recordings(folder, require_ana=False)
        if not recs:
            QMessageBox.information(self, "No recordings", "No EPG recordings were found in that folder.")
            return
        decoder = self._decoder_from_ui()

        def job(task: TaskWorker):
            pred = self.get_predictor(path)
            written = []
            for i, rec in enumerate(recs):
                if task.stopped():
                    break
                task.report(f"{rec.name} ({i + 1}/{len(recs)})", i / len(recs))
                v = rec.load_signal()
                hn = hour_number(rec.signal_paths[0])
                t0 = (hn - 1) * 3600.0 if hn else 0.0
                sub = lambda f, i=i: task.report(f"{rec.name} ({i + 1}/{len(recs)})", (i + f) / len(recs))
                dense = (pred.predict_dense(v, sub, task.stopped, decoder=decoder) if pred.kind == "segmenter"
                         else pred.predict_dense(v, sub, task.stopped))
                pts = dense_to_points(dense, v, fs=100, t0=t0)
                out = os.path.join(os.path.dirname(rec.signal_paths[0]), f"{rec.name}_pred.ANA")
                write_ana(out, pts, t0 + len(v) / 100.0)
                task.log(f"Wrote {os.path.basename(out)} ({len(pts) - 1} transitions)")
                written.append(out)
            return written

        w = TaskWorker(job, "batch", self)
        w.progress.connect(lambda m, f: (self.pred_status.setText(m), self.pred_progress.setValue(int(f * 1000))))
        w.message.connect(self.log)
        w.done.connect(lambda r: (self.pred_status.setText(f"Wrote {len(r)} predicted .ANA files"), self.pred_progress.setValue(1000)))
        w.failed.connect(lambda e: QMessageBox.critical(self, "Batch prediction failed", e))
        w.cancelled.connect(lambda: self.pred_status.setText("Cancelled"))
        self._pred_worker = w
        self._start_worker(w)

    def cancel_prediction(self):
        w = getattr(self, "_pred_worker", None)
        if w is not None and w.isRunning():
            w.stop()
            self.pred_status.setText("Cancelling…")

    def open_evaluation(self):
        from .evaluation import EvaluationDialog
        dlg = EvaluationDialog(self)
        dlg.exec()

    # ------------------------------------------------------------------ shutdown
    def closeEvent(self, ev):
        if not self._confirm_discard():
            ev.ignore()
            return
        running = [w for w in self.workers if w.isRunning()]
        if running:
            r = QMessageBox.question(self, "Work in progress", "Training or prediction is still running. Stop it and quit?")
            if r != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
            for w in running:
                w.stop()
            for w in running:
                w.wait(15000)
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("window_state", self.saveState())
        super().closeEvent(ev)


def main():
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("NalamLab")
    theme.apply_theme(app)
    win = EPGStudio()
    win.show()
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        win.open_recording(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
