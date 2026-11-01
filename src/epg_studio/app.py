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
    QListWidget, QAbstractItemView, QAbstractSpinBox, QToolButton, QButtonGroup, QApplication, QCheckBox, QComboBox, QDialog, QDockWidget, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QScrollBar, QSizePolicy,
    QSpinBox, QSplitter, QStackedWidget, QTableView, QTabWidget, QToolBar, QVBoxLayout, QWidget,
)
from scipy import signal as sp_signal

from . import disco, theme
from .decoding import DecoderConfig
from .epg_io import (
    Recording, scan_recordings, END_CODES, GUIDELINES, set_waveforms, waveforms, AnnotationPoint, check_rules, dense_to_points, discover_recordings,
    hour_number, hourly_sequence, merge_consecutive, points_to_dense, read_ana, read_signal_file,
    read_signal_files, waveform_color, waveform_name, write_ana,
)
from .metrics import evaluate
from .widgets import AnnotationTableModel, MarkerLayer, SegmentBand, TimeDelegate, WaveformDelegate, TrainingMonitor, WheelGuard, add_step_buttons, envelope
from .workers import TaskWorker
from .settings_dialog import WaveformSettingsDialog, key_text, load_waveforms, save_waveforms

APP_NAME = "EPG Studio"
SPEC_MAX_SEC = 1800.0
UNDO_LIMIT = 200
# Fixed time windows (seconds) offered in the toolbar; None = whole recording
X_WINDOWS = [(5, "5 s"), (10, "10 s"), (15, "15 s"), (30, "30 s"), (60, "1 min"), (120, "2 min"),
             (300, "5 min"), (600, "10 min"), (1800, "30 min"), (3600, "1 h"), (None, "Whole recording")]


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
        set_waveforms(load_waveforms(self.settings))
        self._wave_actions: List[QAction] = []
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
        self.pred_path = ""        # file the predicted track was loaded from / saved to
        self.pred_dirty = False    # predictions not yet saved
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
        app = QApplication.instance()
        if app is not None and not getattr(app, "_epg_wheel_guard", None):
            app._epg_wheel_guard = WheelGuard(app)
            app.installEventFilter(app._epg_wheel_guard)
        for sb in self.findChildren(QAbstractSpinBox):
            sb.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            sb.setKeyboardTracking(False)
            if sb is self.y_span or not add_step_buttons(sb):
                sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        self.refresh_dataset_summary()
        self.refresh_models()
        self._refresh_start_options()
        self._update_enabled()
        from .decoding import FAST_DECODER
        if not FAST_DECODER:
            self.log("Note: numba is not installed, so decoding runs about 25x slower. "
                     "Install it with `uv add numba` (or `pip install numba`).")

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
        tb.addWidget(QLabel("Window"))
        self.xwin_combo = QComboBox()
        for sec, label in X_WINDOWS:
            self.xwin_combo.addItem(label, sec)
        saved = self.settings.value("snap_window", 10)
        try:
            saved = None if saved in (None, "None", "") else float(saved)
        except (TypeError, ValueError):
            saved = 10.0
        idx = next((i for i, (sec, _) in enumerate(X_WINDOWS) if sec == saved), 1)
        self.xwin_combo.setCurrentIndex(idx)
        self.xwin_combo.setToolTip("Time window to snap to. Press Snap (or W) to apply it.")
        self.xwin_combo.currentIndexChanged.connect(
            lambda _i: self.settings.setValue("snap_window", self.xwin_combo.currentData() or "None"))
        self.xwin_combo.setMaximumWidth(150)
        tb.addWidget(self.xwin_combo)
        self.act_snap = QAction("Snap", self, shortcut=QKeySequence("W"),
                                triggered=lambda: self.set_x_window(self.xwin_combo.currentData()))
        self.act_snap.setToolTip("Snap the view to the selected window (W). Anchors on the cursor when it is on "
                                 "screen. Page Up / Page Down then step one window at a time.")
        tb.addAction(self.act_snap)
        self.xwin_label = QLabel("")
        self.xwin_label.setMinimumWidth(64)
        self.xwin_label.setToolTip("Width of the current view")
        tb.addWidget(self.xwin_label)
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
        m.addAction(QAction("Save predictions (_pred.ANA)…", self, triggered=self.save_pred_ana))
        m.addSeparator()
        m.addAction(QAction("New empty manual annotation…", self, triggered=lambda: self.clear_manual(detach=True)))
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
        e.addAction(QAction("Copy all predictions to manual", self, triggered=lambda: self.copy_predictions_to_manual(False)))
        e.addAction(QAction("Copy predictions in visible window to manual", self, shortcut=QKeySequence("Ctrl+Shift+V"),
                            triggered=lambda: self.copy_predictions_to_manual(True)))
        e.addAction(QAction("Clear predicted track", self, triggered=self.clear_predictions))
        e.addAction(QAction("Clear manual annotation…", self, triggered=self.clear_manual))
        e.addSeparator()
        e.addAction(QAction("Check annotation rules", self, triggered=self.show_rule_report))

        v = mb.addMenu("&View")
        v.addAction(self.act_fit_y)
        v.addAction(self.act_spec)
        v.addAction(self.dock.toggleViewAction())
        v.addSeparator()
        for txt, key, fn in [("Previous window", "PgUp", lambda: self.pan(-1.0)), ("Next window", "PgDown", lambda: self.pan(1.0)),
                             ("Pan left", "Left", lambda: self.pan(-0.5)), ("Pan right", "Right", lambda: self.pan(0.5)),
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
        o.addSeparator()
        o.addAction(QAction("Waveforms, keys and colours…", self, shortcut=QKeySequence("Ctrl+,"),
                            triggered=self.edit_waveforms))

        h = mb.addMenu("&Help")
        h.addAction(QAction("Keyboard shortcuts", self, shortcut=QKeySequence("F1"), triggered=self.show_shortcuts))

        self._rebuild_wave_shortcuts()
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

    def _make_table(self, model: AnnotationTableModel, editable: bool) -> QTableView:
        t = QTableView()
        t.setModel(model)
        t.setAlternatingRowColors(True)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        t.verticalHeader().setVisible(False)
        t.verticalHeader().setDefaultSectionSize(22)
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col in (0, 6):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        if editable:
            t.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked |
                              QAbstractItemView.EditTrigger.SelectedClicked |
                              QAbstractItemView.EditTrigger.EditKeyPressed)
            self._wave_delegate = WaveformDelegate(t)
            self._time_delegate = TimeDelegate(t)
            t.setItemDelegateForColumn(1, self._wave_delegate)
            t.setItemDelegateForColumn(2, self._time_delegate)
        else:
            t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        return t

    def _annotate_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.wave_box = QWidget()
        self.wave_grid = QGridLayout(self.wave_box)
        self.wave_grid.setContentsMargins(0, 0, 0, 0)
        self.wave_grid.setSpacing(4)
        lay.addWidget(self.wave_box)
        self._rebuild_wave_buttons()

        self.ann_tabs = QTabWidget()
        self.ann_tabs.setDocumentMode(True)
        self.ann_tabs.currentChanged.connect(self._on_ann_tab_changed)
        lay.addWidget(self.ann_tabs, 1)

        # ---- Manual track
        mw = QWidget()
        ml = QVBoxLayout(mw)
        ml.setContentsMargins(0, 6, 0, 0)
        ml.setSpacing(6)
        self.manual_info = _muted("")
        ml.addWidget(self.manual_info)
        self.table_model = AnnotationTableModel("manual")
        self.table_model.on_edit = self._on_table_edit
        self.table = self._make_table(self.table_model, editable=True)
        self.table.selectionModel().currentRowChanged.connect(self._on_table_row)
        self.table.customContextMenuRequested.connect(self._table_menu)
        ml.addWidget(self.table, 1)
        self.rules_label = QPushButton("")
        self.rules_label.setFlat(True)
        self.rules_label.setStyleSheet(f"text-align: left; color: {theme.WARNING}; border: none; padding: 2px;")
        self.rules_label.clicked.connect(self.show_rule_report)
        ml.addWidget(self.rules_label)
        r1 = QHBoxLayout()
        self.btn_undo = _button("Undo", tip="Ctrl+Z")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_delete = _button("Delete", tip="Delete the selected marker (Del)")
        self.btn_delete.clicked.connect(self.delete_selected)
        b_load = _button("Load…", tip="Load a manual .ANA file")
        b_load.clicked.connect(self.load_ana_dialog)
        r1.addWidget(self.btn_undo); r1.addWidget(self.btn_delete); r1.addStretch(1); r1.addWidget(b_load)
        ml.addLayout(r1)
        r2 = QHBoxLayout()
        b_save = _button("Save manual .ANA", "primary", "Ctrl+S")
        b_save.clicked.connect(self.save_ana)
        b_saveas = _button("Save as…", tip="Ctrl+Shift+S")
        b_saveas.clicked.connect(lambda: self.save_ana(ask=True))
        r2.addWidget(b_save, 1); r2.addWidget(b_saveas)
        ml.addLayout(r2)
        self.ann_tabs.addTab(mw, "Manual")

        # ---- Predicted track
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(0, 6, 0, 0)
        pl.setSpacing(6)
        self.pred_info = _muted("")
        pl.addWidget(self.pred_info)
        self.pred_model = AnnotationTableModel("pred")
        self.pred_table = self._make_table(self.pred_model, editable=False)
        self.pred_table.selectionModel().currentRowChanged.connect(self._on_pred_table_row)
        self.pred_table.customContextMenuRequested.connect(self._pred_table_menu)
        pl.addWidget(self.pred_table, 1)
        r3 = QHBoxLayout()
        self.btn_copy_all = _button("Copy all to manual", "primary",
                                    "Replace the manual track with the predictions over the predicted span, then "
                                    "correct it in the Manual tab (Ctrl+Z undoes)")
        self.btn_copy_all.clicked.connect(lambda: self.copy_predictions_to_manual(window_only=False))
        self.btn_copy_view = _button("Copy visible window",
                                     tip="Replace only the manual markers inside the time window on screen")
        self.btn_copy_view.clicked.connect(lambda: self.copy_predictions_to_manual(window_only=True))
        r3.addWidget(self.btn_copy_all, 1); r3.addWidget(self.btn_copy_view, 1)
        pl.addLayout(r3)
        r4 = QHBoxLayout()
        self.btn_save_pred = _button("Save predictions", tip="Saved as <recording>_pred.ANA so it is never mistaken "
                                                              "for a corrected annotation")
        self.btn_save_pred.clicked.connect(self.save_pred_ana)
        b_lp = _button("Load…", tip="Load a predicted .ANA file")
        b_lp.clicked.connect(self.load_pred_dialog)
        self.btn_clear_pred = _button("Clear")
        self.btn_clear_pred.clicked.connect(self.clear_predictions)
        r4.addWidget(self.btn_save_pred, 1); r4.addWidget(b_lp); r4.addWidget(self.btn_clear_pred)
        pl.addLayout(r4)
        self.ann_tabs.addTab(pw, "Predicted")
        return w

    def _train_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        g = QGroupBox("Data")
        self.data_group = g
        f = QFormLayout(g)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.data_list = QListWidget()
        self.data_list.setMaximumHeight(96)
        self.data_list.setTextElideMode(Qt.TextElideMode.ElideLeft)
        self.data_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.data_list.setSizeAdjustPolicy(QListWidget.SizeAdjustPolicy.AdjustIgnored)
        self.data_list.setMinimumWidth(80)
        self.data_list.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.data_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.data_list.setToolTip("Folders searched for recordings (.D0x/.A0x) with matching .ANA files")
        import json as _json
        try:
            folders = _json.loads(self.settings.value("train_folders", "[]")) or []
        except ValueError:
            folders = []
        if not folders:
            folders = [self.settings.value("train_dir", self.data_dir)]
        for d in folders:
            if d:
                self._add_folder_item(d)
        f.addRow("Folders", self.data_list)
        r = QHBoxLayout()
        b_add = _button("Add folder…")
        b_add.clicked.connect(self.browse_data_dir)
        b_rm = _button("Remove")
        b_rm.clicked.connect(self.remove_data_dirs)
        self.data_recursive = QCheckBox("Include subfolders")
        self.data_recursive.setChecked(self.settings.value("train_recursive", True, type=bool))
        self.data_recursive.setToolTip("Search every folder below the listed ones. Annotations are matched next to the "
                                       "recordings, in a sibling <folder>_ANA folder, in an ANA subfolder, or in an "
                                       "<ancestor>_ANA folder up to two levels above.")
        self.data_recursive.toggled.connect(self.refresh_dataset_summary)
        r.addWidget(b_add); r.addWidget(b_rm); r.addStretch(1)
        f.addRow("", r)
        f.addRow("", self.data_recursive)
        self.data_summary = _muted("")
        self.data_details_btn = QPushButton("Show matched files / export…")
        self.data_details_btn.setFlat(True)
        self.data_details_btn.setStyleSheet(f"text-align: left; color: {theme.ACCENT}; border: none; padding: 0;")
        self.data_details_btn.clicked.connect(self.show_dataset_details)
        sv = QVBoxLayout(); sv.setSpacing(2); sv.addWidget(self.data_summary); sv.addWidget(self.data_details_btn)
        f.addRow("", sv)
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
        self.model_kind.currentIndexChanged.connect(lambda i: (self.model_stack.setCurrentIndex(i),
                                                               self._refresh_start_options()))
        v2.addWidget(self.model_kind)
        sf = QFormLayout()
        sf.setContentsMargins(0, 4, 0, 0)
        self.start_mode = QComboBox()
        self.start_mode.addItem("From scratch", "scratch")
        self.start_mode.addItem("Fine-tune from a checkpoint", "finetune")
        self.start_mode.addItem("Resume a stopped run", "resume")
        self.start_mode.setToolTip("Fine-tune: new run that starts from a checkpoint's weights (any data).\n"
                                   "Resume: continue a run where it stopped, with its own data, split and settings.")
        self.start_mode.currentIndexChanged.connect(self._refresh_start_options)
        sf.addRow("Start", self.start_mode)
        rr = QHBoxLayout()
        self.start_ckpt = QComboBox()
        self.start_ckpt.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.start_ckpt.setMinimumContentsLength(10)
        self.start_ckpt.currentIndexChanged.connect(self._on_start_ckpt_changed)
        self.start_browse = _button("Browse…")
        self.start_browse.clicked.connect(self._browse_start_ckpt)
        rr.addWidget(self.start_ckpt, 1); rr.addWidget(self.start_browse)
        self.start_ckpt_row = QWidget(); self.start_ckpt_row.setLayout(rr); rr.setContentsMargins(0, 0, 0, 0)
        sf.addRow("Checkpoint", self.start_ckpt_row)
        self._start_form = sf
        self.start_info = _muted("")
        sf.addRow(self.start_info)
        v2.addLayout(sf)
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

        self.monitor = TrainingMonitor()
        lay.addWidget(self.monitor)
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
        self.seg_cal_full = QCheckBox("Calibrate decoder on all validation data")
        self.seg_cal_full.setToolTip("By default the decoder is calibrated on the same validation sample used each "
                                     "epoch (up to 12 h, spread across all validation recordings), reusing the "
                                     "network output of the best epoch, which makes it nearly instant. Tick this to "
                                     "re-run the network on every validation recording instead (slower).")
        f.addRow("", self.seg_cal_full)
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
        for b in (self.btn_copy_all, self.btn_copy_view, self.btn_save_pred, self.btn_clear_pred):
            b.setEnabled(bool(self.pred))
        if hasattr(self, "ann_tabs"):
            self._update_track_labels()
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
        if not same_recording:
            self.pred, self.pred_label, self.pred_path, self.pred_dirty = [], "", "", False
            self._load_matching_ana(path)
            self._load_matching_pred(paths[0])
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
        from .epg_io import find_ana
        self.ana_path = ""
        ana_path = find_ana(path)
        if ana_path:
            try:
                ana = read_ana(ana_path)
            except Exception as exc:
                self.log(f"Could not read {os.path.basename(ana_path)}: {exc}")
                ana = None
            if ana is not None and ana.points:
                self.manual = ana.points
                self.ana_path = ana_path
                self.ana_encoding, self.ana_end_code = ana.encoding, ana.end_code
                return
        self.manual = [AnnotationPoint(1, round(self.t0, 2), float(self.v[0]) if len(self.v) else 0.0)]
        self.ana_encoding, self.ana_end_code = "utf-8", 12

    def _load_matching_pred(self, signal_path: str):
        """Load ``<recording>_pred.ANA`` (e.g. from batch prediction) into the predicted track."""
        from .epg_io import _ana_dirs_for, match_key
        base = os.path.splitext(os.path.basename(signal_path))[0]
        target = match_key(base)
        for d in _ana_dirs_for(os.path.dirname(signal_path) or "."):
            if not os.path.isdir(d):
                continue
            for fname in sorted(os.listdir(d)):
                b, ext = os.path.splitext(fname)
                if ext.lower() != ".ana" or not b.lower().endswith("_pred"):
                    continue
                if match_key(b[:-5]) != target:
                    continue
                try:
                    ana = read_ana(os.path.join(d, fname))
                except Exception:
                    continue
                if ana.points:
                    self.pred, self.pred_label = ana.points, fname
                    self.pred_path, self.pred_dirty = os.path.join(d, fname), False
                    self.log(f"Loaded existing predictions {fname}")
                    return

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
        self.pred_path, self.pred_dirty = path, False
        if self.view_mode == "manual":
            self.mode_combo.setCurrentIndex(0)
        self.ann_tabs.setCurrentIndex(1)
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

    @staticmethod
    def _with_pred_suffix(path: str) -> str:
        base, ext = os.path.splitext(path)
        if not base.lower().endswith("_pred"):
            base += "_pred"
        return base + (ext if ext.lower() == ".ana" else ".ANA")

    def save_pred_ana(self, ask: bool = True) -> bool:
        """Save the predicted track. The file name always ends in ``_pred`` so an
        uncorrected prediction is never confused with a checked annotation."""
        if not self.pred:
            QMessageBox.information(self, "No predictions", "Run a prediction or load a predicted .ANA first.")
            return False
        base = os.path.splitext(self.hour_paths[0] if self.hour_paths else self.file_path)[0]
        path = self.pred_path or (base + "_pred.ANA")
        if ask:
            path, _ = QFileDialog.getSaveFileName(self, "Save predictions (file name ends in _pred)", path,
                                                  "Stylet+ annotation (*.ANA)")
            if not path:
                return False
        path = self._with_pred_suffix(path)
        if self.ana_path and os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(self.ana_path)):
            QMessageBox.warning(self, "Choose another name", "That is the manual annotation file.")
            return False
        end = max([p.time_sec for p in self.pred if p.is_end] + [round(self.t_end, 2)])
        try:
            write_ana(path, self.pred, end)
        except Exception as exc:
            QMessageBox.critical(self, "Could not save", str(exc))
            return False
        self.pred_path, self.pred_dirty = path, False
        self.statusBar().showMessage(f"Saved predictions to {os.path.basename(path)}", 5000)
        self._update_track_labels()
        return True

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

    def set_x_window(self, sec: Optional[float]):
        """Fixed-width time window, Stylet+ style. Anchors on the cursor when it is
        visible (cursor 25% from the left), otherwise keeps the current left edge."""
        if not self.has_signal():
            return
        if sec is None:
            self.plot.setXRange(self.t0, self.t_end, padding=0)
            return
        w = min(float(sec), self.t_end - self.t0)
        lo, hi = self.plot.viewRange()[0]
        start = self.cursor_t - 0.25 * w if lo <= self.cursor_t <= hi else lo
        start = float(np.clip(start, self.t0, max(self.t0, self.t_end - w)))
        self.plot.setXRange(start, start + w, padding=0)

    def _sync_xwin_buttons(self, lo: float, hi: float):
        if not self.has_signal():
            self.xwin_label.setText("")
            return
        w = hi - lo
        if w < 120:
            txt = f"{w:.1f} s"
        elif w < 7200:
            txt = f"{w / 60:.1f} min"
        else:
            txt = f"{w / 3600:.2f} h"
        self.xwin_label.setText(f"view {txt}")

    def _after_view_change(self, lo: float, hi: float):
        self._sync_xwin_buttons(lo, hi)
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
        w = hi - lo
        new_lo = lo + w * frac
        if self.has_signal():
            new_lo = float(np.clip(new_lo, self.t0, max(self.t0, self.t_end - w)))
        self.plot.setXRange(new_lo, new_lo + w, padding=0)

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
        self.table_model.set_data(self.manual, self.pred, end, issues)
        self.table.setColumnHidden(4, not self.pred)
        self.table.setColumnHidden(5, not self.pred)
        self.pred_model.set_data(self.pred, self.manual if len(self.manual) > 1 else [], end)
        self.pred_table.setColumnHidden(4, len(self.manual) <= 1)
        self.pred_table.setColumnHidden(5, len(self.manual) <= 1)
        self.pred_table.setColumnHidden(6, True)
        self._update_track_labels()
        self._update_cursor_status()
        self._update_enabled()

    def _snapshot(self):
        return ([p.copy() for p in self.manual], self.ana_path)

    def _restore(self, snap):
        pts, path = snap if isinstance(snap, tuple) else (snap, self.ana_path)
        self.manual, self.ana_path = pts, path

    def _push_undo(self):
        self.undo_stack.append(self._snapshot())
        if len(self.undo_stack) > UNDO_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self._update_enabled()

    def undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append(self._snapshot())
        self._restore(self.undo_stack.pop())
        self._set_dirty(True)
        self.refresh_tracks()

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append(self._snapshot())
        self._restore(self.redo_stack.pop())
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
        if self.ann_tabs.currentIndex() == 0:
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
        if not (0 <= row < self.table_model.rowCount()):
            return
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.scrollTo(self.table_model.index(row, 0))
        self.table.blockSignals(False)

    def _on_table_row(self, current, _prev):
        row = current.row()
        if not (0 <= row < len(self.manual)):
            return
        t = self.manual[row].time_sec
        self.center_on(t)
        self.set_cursor(t)
        if row in self._marker_map:
            self.manual_markers.set_selected(self._marker_map.index(row))

    def _on_pred_table_row(self, current, _prev):
        row = current.row()
        if 0 <= row < len(self.pred):
            t = self.pred[row].time_sec
            self.center_on(t)
            self.set_cursor(t)

    def _on_table_edit(self, row: int, col: int, value) -> bool:
        """Inline edits in the manual table: column 1 = waveform, column 2 = start time."""
        if not (0 <= row < len(self.manual)) or self.manual[row].is_end:
            return False
        if col == 1:
            code = int(value)
            if code == self.manual[row].code:
                return False
            QTimer.singleShot(0, lambda: self._set_code(row, code))
            return True
        if col == 2:
            try:
                t = round(float(str(value).replace(",", ".")), 2)
            except ValueError:
                return False
            if not (self.t0 <= t < self.t_end):
                self.statusBar().showMessage(f"{t:.2f} s is outside the loaded recording "
                                             f"({self.t0:.0f}–{self.t_end:.0f} s)", 5000)
                return False
            if any(abs(p.time_sec - t) < 0.005 for i, p in enumerate(self.manual) if i != row):
                self.statusBar().showMessage(f"There is already a marker at {t:.2f} s", 5000)
                return False
            self._push_undo()
            p = self.manual[row]
            p.time_sec = t
            p.voltage = float(self.v[int(np.clip(round((t - self.t0) * self.fs), 0, len(self.v) - 1))])
            ends = [q for q in self.manual if q.is_end]
            self.manual = merge_consecutive([q for q in self.manual if not q.is_end]) + ends
            self._set_dirty(True)
            QTimer.singleShot(0, lambda: (self.refresh_tracks(), self._select_manual_at(t), self.center_on(t),
                                          self.set_cursor(t)))
            return True
        return False

    def _on_ann_tab_changed(self, idx: int):
        if idx == 1 and self.view_mode == "manual":
            self.mode_combo.setCurrentIndex(0)      # make the predicted track visible on the plot

    def _update_track_labels(self):
        n_m = sum(1 for p in self.manual if not p.is_end)
        n_p = sum(1 for p in self.pred if not p.is_end)
        self.ann_tabs.setTabText(0, f"Manual ({n_m}){' •' if self.dirty else ''}")
        self.ann_tabs.setTabText(1, f"Predicted ({n_p}){' •' if self.pred_dirty else ''}")
        if self.ana_path:
            m_txt = f"File: {os.path.basename(self.ana_path)}" + ("  ·  unsaved changes" if self.dirty else "  ·  saved")
        else:
            m_txt = "Not saved yet" + ("  ·  unsaved changes" if self.dirty else "")
        self.manual_info.setText(m_txt + "  ·  double-click Start or Wave to edit")
        if not self.pred:
            p_txt = "No predictions. Run one from the Predict tab or load a _pred.ANA file."
        else:
            src = self.pred_label or "predictions"
            where = (f"saved as {os.path.basename(self.pred_path)}" if self.pred_path and not self.pred_dirty
                     else "not saved")
            p_txt = f"Source: {src}  ·  {where}  ·  uncorrected"
        self.pred_info.setText(p_txt)

    def _code_menu(self, menu: QMenu, idx: int):
        sub = menu.addMenu("Change to")
        for w in waveforms():
            k = key_text(w.key)
            a = sub.addAction(f"{w.name}" + (f"\t{k}" if k else ""))
            a.triggered.connect(lambda _c=False, c=w.code, i=idx: self._set_code(i, c))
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
        row = self.table.indexAt(pos).row()
        if not (0 <= row < len(self.manual)) or self.manual[row].is_end:
            return
        menu = QMenu(self)
        self._code_menu(menu, row)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _pred_table_menu(self, pos):
        menu = QMenu(self)
        menu.addAction("Copy all predictions to manual", lambda: self.copy_predictions_to_manual(False))
        menu.addAction("Copy predictions in visible window to manual", lambda: self.copy_predictions_to_manual(True))
        menu.addSeparator()
        menu.addAction("Save predictions…", self.save_pred_ana)
        menu.exec(self.pred_table.viewport().mapToGlobal(pos))

    @staticmethod
    def _state_code_at(pts: List[AnnotationPoint], t: float) -> Optional[int]:
        """Code active at time t (None before the first row or after an end marker)."""
        code = None
        for p in pts:
            if p.time_sec > t + 1e-9:
                break
            code = None if p.is_end else p.code
        return code

    def copy_predictions_to_manual(self, window_only: bool = False):
        """Replace manual markers with predictions over the predicted span (or only
        the visible window) so they can be corrected. The joins are kept clean: the
        predicted state starts exactly at the window start, and the manual state that
        was there before resumes at the window end."""
        if not self.pred or not self.has_signal():
            return
        body = [p for p in self.pred if not p.is_end and self.t0 - 1e-6 <= p.time_sec < self.t_end]
        if not body:
            QMessageBox.information(self, "No predictions here", "There are no predictions for the loaded part of the recording.")
            return
        if window_only:
            lo, hi = self.plot.viewRange()[0]
            lo, hi = round(max(lo, self.t0), 2), round(min(hi, self.t_end), 2)
        else:
            lo = body[0].time_sec
            after = [p.time_sec for p in self.pred if p.is_end and p.time_sec > lo]
            hi = round(min(after[0] if after else self.t_end, self.t_end), 2)
        new = [p.copy() for p in self.pred if not p.is_end and lo <= p.time_sec < hi]
        start_code = self._state_code_at(self.pred, lo)
        if start_code is not None and not any(abs(p.time_sec - lo) < 1e-6 for p in new):
            i = int(np.clip(round((lo - self.t0) * self.fs), 0, len(self.v) - 1))
            new.insert(0, AnnotationPoint(start_code, lo, float(self.v[i])))
        if not new:
            QMessageBox.information(self, "No predictions here", "There are no predictions in the visible window.")
            return
        self._push_undo()
        resume_code = self._state_code_at(self.manual, hi)
        keep = [p for p in self.manual if not p.is_end and (p.time_sec < lo - 1e-6 or p.time_sec >= hi - 1e-6)]
        if hi < self.t_end - 1e-6 and resume_code is not None and not any(abs(p.time_sec - hi) < 1e-6 for p in keep):
            i = int(np.clip(round((hi - self.t0) * self.fs), 0, len(self.v) - 1))
            keep.append(AnnotationPoint(resume_code, hi, float(self.v[i])))
        ends = [p for p in self.manual if p.is_end]
        self.manual = merge_consecutive(keep + new) + ends
        self._set_dirty(True)
        if self.view_mode != "compare":
            self.mode_combo.setCurrentIndex(0)     # keep predictions visible as a reference
        self.ann_tabs.setCurrentIndex(0)
        self.refresh_tracks()
        what = f"{lo:.1f}–{hi:.1f} s" if window_only else "the predicted span"
        self.statusBar().showMessage(f"Copied {len(new)} predicted markers over {what} into the manual track — "
                                     "drag them into place, then save (Ctrl+Z undoes)", 8000)

    def accept_predictions(self):
        self.copy_predictions_to_manual(window_only=False)

    def clear_predictions(self):
        if self.pred_dirty and self.pred and QMessageBox.question(
                self, "Clear predictions", "These predictions have not been saved. Clear them anyway?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.pred, self.pred_label, self.pred_path, self.pred_dirty = [], "", "", False
        self.refresh_tracks()

    def clear_manual(self, detach: bool = False):
        """Remove every manual marker (undoable). ``detach`` also forgets the
        .ANA file it came from, so the next save asks for a file name instead of
        overwriting the original."""
        n = sum(1 for p in self.manual if not p.is_end)
        if not self.has_signal() or (n <= 1 and not detach):
            return
        where = f" from {os.path.basename(self.ana_path)}" if self.ana_path else ""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("New empty annotation" if detach else "Clear manual annotation")
        box.setText(f"Remove all {n} manual markers{where}?")
        info = "The file on disk is not changed until you save. Ctrl+Z restores the markers."
        if detach:
            info += "\nThe annotation will no longer be linked to that file; saving will ask for a new name."
        box.setInformativeText(info)
        b_ok = box.addButton("Clear markers", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not b_ok:
            return
        self._push_undo()
        self.manual = [AnnotationPoint(1, round(self.t0, 2), float(self.v[0]) if self.has_signal() else 0.0)]
        if detach:
            self.ana_path = ""
        self._set_dirty(True)
        self.ann_tabs.setCurrentIndex(0)
        self.refresh_tracks()
        self.statusBar().showMessage(f"Cleared {n} manual markers (Ctrl+Z to undo)", 6000)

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

    # ------------------------------------------------------------------ waveform settings
    def _rebuild_wave_buttons(self):
        while self.wave_grid.count():
            item = self.wave_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        shown = [w for w in waveforms() if w.button]
        cols = 4 if len(shown) <= 12 else 5
        for i, w in enumerate(shown):
            k = key_text(w.key)
            b = _button(f"{k}   {w.name}" if k else w.name, "wave",
                        f"Insert {w.name} ({w.desc or 'code ' + str(w.code)}) at the cursor"
                        + (f"  —  key {k}" if k else "") + f"\nStylet+ code {w.code}")
            b.setStyleSheet(f"QPushButton {{ border-left: 4px solid {w.color}; }}")
            b.clicked.connect(lambda _c=False, c=w.code: self.insert_marker(c))
            self.wave_grid.addWidget(b, i // cols, i % cols)

    def _rebuild_wave_shortcuts(self):
        for a in self._wave_actions:
            self.removeAction(a)
            a.deleteLater()
        self._wave_actions = []
        for w in waveforms():
            if not w.key:
                continue
            a = QAction(f"Insert {w.name}", self, shortcut=QKeySequence(w.key))
            a.triggered.connect(lambda _c=False, c=w.code: self.insert_marker(c))
            self.addAction(a)
            self._wave_actions.append(a)

    def _reserved_keys(self) -> dict:
        out = {}
        wave = set(id(a) for a in self._wave_actions)
        for a in self.findChildren(QAction):
            if id(a) in wave:
                continue
            for seq in a.shortcuts():
                if not seq.isEmpty():
                    out[seq.toString(QKeySequence.SequenceFormat.PortableText)] = a.text().replace("&", "")
        return out

    def edit_waveforms(self):
        dlg = WaveformSettingsDialog(self, self._reserved_keys())
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        used = {p.code for p in self.manual + self.pred if not p.is_end}
        removed = sorted(c for c in used if c not in {w.code for w in dlg.result_defs})
        if removed:
            QMessageBox.information(self, "Codes still in use",
                                    "These codes are in the current annotation but no longer defined; they are kept "
                                    f"as-is and shown in grey: {', '.join(map(str, removed))}")
        set_waveforms(dlg.result_defs)
        save_waveforms(self.settings, dlg.result_defs)
        self._rebuild_wave_buttons()
        self._rebuild_wave_shortcuts()
        self.refresh_tracks()
        self.statusBar().showMessage("Waveform settings saved", 4000)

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
        keyed = ", ".join(f"{key_text(w.key)} {w.name}" for w in waveforms() if w.key)
        rows = [("Waveform keys", f"{keyed}  (change in Options → Waveforms, keys and colours)"),
                ("Click", "Place the cursor"), ("Drag marker", "Move a transition"), ("Right-click marker", "Change code / delete"),
                ("Del", "Delete selected marker"), ("Ctrl+Z / Ctrl+Shift+Z", "Undo / redo"),
                ("Wheel", "Zoom time"), ("Shift+wheel", "Pan voltage"), ("Ctrl+wheel", "Zoom voltage"),
                ("← / →", "Pan half a window"), ("Page Up / Down", "Previous / next full window"), ("Shift+← / →", "Previous / next marker"), ("= / -", "Zoom in / out"),
                ("F", "Fit voltage axis"), ("W", "Snap to the selected time window"), ("Ctrl+← / →", "Previous / next hour"), ("Ctrl+S", "Save .ANA")]
        html = "<table cellspacing='6'>" + "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in rows) + "</table>"
        QMessageBox.information(self, "Keyboard shortcuts", html)

    # ------------------------------------------------------------------ training
    def train_folders(self) -> List[str]:
        return [self.data_list.item(i).text() for i in range(self.data_list.count())]

    def _add_folder_item(self, d: str):
        self.data_list.addItem(d)
        self.data_list.item(self.data_list.count() - 1).setToolTip(d)

    def _set_train_folders(self, folders: List[str]):
        self.data_list.clear()
        for d in folders:
            self._add_folder_item(d)
        self.refresh_dataset_summary()

    def browse_data_dir(self):
        start = self.train_folders()[-1] if self.train_folders() else self.data_dir
        d = QFileDialog.getExistingDirectory(self, "Folder with recordings and .ANA files", start)
        if d and d not in self.train_folders():
            self._add_folder_item(d)
            self.refresh_dataset_summary()

    def remove_data_dirs(self):
        for item in self.data_list.selectedItems():
            self.data_list.takeItem(self.data_list.row(item))
        self.refresh_dataset_summary()

    def _scan_training_data(self):
        return scan_recordings(self.train_folders(), recursive=self.data_recursive.isChecked())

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
        import json as _json
        self.settings.setValue("train_folders", _json.dumps(self.train_folders()))
        self.settings.setValue("train_recursive", self.data_recursive.isChecked())
        if not self.train_folders():
            self.data_summary.setText("Add one or more folders that contain recordings and .ANA files.")
            self.data_details_btn.setVisible(False)
            self._last_scan = None
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            rep = self._scan_training_data()
        finally:
            QApplication.restoreOverrideCursor()
        self._last_scan = rep
        hours = 0.0
        for r in rep.recordings:
            try:
                hours += sum(max(0, os.path.getsize(p) - 64) for p in r.signal_paths) / 4 / self.fs / 3600
            except OSError:
                pass
        n_dirs = len({os.path.dirname(r.signal_paths[0]) for r in rep.recordings})
        text = (f"{len(rep.recordings)} annotated recordings in {n_dirs} folder{'s' if n_dirs != 1 else ''}, ≈{hours:.1f} h"
                if rep.recordings else f"No recordings with matching .ANA files ({rep.folders_scanned} folders searched).")
        issues = []
        if rep.unmatched_signals:
            issues.append(f"{len(rep.unmatched_signals)} recording(s) without an .ANA")
        if rep.unmatched_anas:
            issues.append(f"{len(rep.unmatched_anas)} .ANA without a recording")
        if issues:
            text += f"<br><span style='color:{theme.WARNING}'>{' · '.join(issues)}</span>"
        self.data_summary.setText(text)
        self.data_summary.setTextFormat(Qt.TextFormat.RichText)
        self.data_details_btn.setVisible(bool(rep.recordings or issues))

    def show_dataset_details(self):
        from .dataset_dialog import DatasetReportDialog
        rep = getattr(self, "_last_scan", None) or self._scan_training_data()
        DatasetReportDialog(self, rep, self.train_folders(), self.data_recursive.isChecked(), self.fs).exec()

    # ---- start mode (scratch / fine-tune / resume)
    def _refresh_start_options(self):
        if not hasattr(self, "start_mode"):
            return
        kind = self.model_kind.currentData()
        resume_item = self.start_mode.model().item(2)
        resume_item.setEnabled(kind == "segmenter")
        if kind != "segmenter" and self.start_mode.currentData() == "resume":
            self.start_mode.setCurrentIndex(0)
        mode = self.start_mode.currentData()
        self._start_form.setRowVisible(self.start_ckpt_row, mode != "scratch")
        self.start_info.setVisible(mode != "scratch")
        from .inference import list_runs
        current = self.start_ckpt.currentData()
        self.start_ckpt.blockSignals(True)
        self.start_ckpt.clear()
        if mode != "scratch":
            for info in list_runs(self.models_edit.text().strip()):
                if info.kind != kind:
                    continue
                run_dir = os.path.dirname(info.path)
                if mode == "resume" and not os.path.isfile(os.path.join(run_dir, "last_model.pt")):
                    continue
                self.start_ckpt.addItem(info.title, info.path)
            for p in getattr(self, "_extra_start_ckpts", []):
                if mode == "finetune":
                    self.start_ckpt.addItem("File: " + os.path.basename(p), p)
            i = self.start_ckpt.findData(current)
            self.start_ckpt.setCurrentIndex(i if i >= 0 else 0)
        self.start_ckpt.blockSignals(False)
        locked = mode == "resume"
        self.data_group.setEnabled(not locked)
        for wdg in (self.seg_batch, self.seg_crop, self.seg_lr, self.seg_split, self.seg_val, self.seg_patience,
                    self.seg_width, self.seg_rare, self.seg_seed):
            wdg.setEnabled(not locked)
        self.seg_width.setEnabled(mode == "scratch")
        for wdg in (self.disco_arch, self.disco_method):
            wdg.setEnabled(mode == "scratch")
        self._on_start_ckpt_changed()

    def _browse_start_ckpt(self):
        path, _ = QFileDialog.getOpenFileName(self, "Checkpoint to start from", self.models_dir,
                                              "PyTorch checkpoint (*.pt *.pth);;All files (*)")
        if path:
            self._extra_start_ckpts = getattr(self, "_extra_start_ckpts", []) + [path]
            if self.start_mode.currentData() == "resume":
                self.start_mode.setCurrentIndex(1)
            self._refresh_start_options()
            self.start_ckpt.setCurrentIndex(self.start_ckpt.findData(path))

    def _on_start_ckpt_changed(self, *_):
        mode = self.start_mode.currentData()
        path = self.start_ckpt.currentData()
        if mode == "scratch":
            self.start_info.setText("")
            return
        if not path:
            self.start_info.setText("No suitable runs found in the models folder." +
                                    (" Runs trained before this version can be fine-tuned but not resumed."
                                     if mode == "resume" else ""))
            return
        run_dir = os.path.dirname(path)
        if mode == "finetune":
            self.start_info.setText("A new run starts from these weights and trains on the data above. "
                                    "The architecture comes from the checkpoint; a lower learning rate "
                                    "(e.g. 5e-4) is usually better for fine-tuning.")
            return
        done = 0
        try:
            with open(os.path.join(run_dir, "training_log.csv")) as f:
                done = max(0, sum(1 for _ in f) - 1)
            import json as _json
            with open(os.path.join(run_dir, "training_config.json"), encoding="utf-8") as f:
                planned = int(_json.load(f).get("train", {}).get("epochs", done))
        except (OSError, ValueError):
            planned = done
        self.seg_epochs.setValue(max(planned, done + 1) if planned > done else done + 10)
        self.start_info.setText(f"{done} epoch(s) done. Training continues in the same folder with the run's own "
                                "recordings, split and settings, up to the epoch count above (you can raise it).")

    def start_training(self):
        out_dir = self.models_edit.text().strip() or self.models_dir
        mode = self.start_mode.currentData()
        ckpt = self.start_ckpt.currentData() if mode != "scratch" else None
        if mode != "scratch" and not ckpt:
            QMessageBox.warning(self, "No checkpoint", "Choose a checkpoint to start from.")
            return
        meta = {"data_folders": self.train_folders(), "recursive": self.data_recursive.isChecked()}
        if mode == "resume":
            import json as _json
            run_dir = os.path.dirname(ckpt)
            try:
                with open(os.path.join(run_dir, "training_config.json"), encoding="utf-8") as f:
                    rcfg = _json.load(f)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Cannot resume", f"Could not read the run settings:\n{exc}")
                return
            recs = [Recording.from_dict(d) for d in rcfg.get("recording_files", [])]
            missing = [r.name for r in recs if not all(os.path.isfile(p) for p in r.signal_paths)]
            if not recs or missing:
                QMessageBox.critical(self, "Cannot resume", "The run's recordings could not be found"
                                     + (f": {', '.join(missing[:5])}" if missing else "."))
                return
        else:
            recs = self._scan_training_data().recordings
            if not recs:
                QMessageBox.warning(self, "No training data", "No recordings with matching .ANA files were found in "
                                    "the listed folders. Use 'Show matched files…' to see what was found.")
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
                                 seed=self.seg_seed.value(), model=asdict(SegmenterConfig(width=self.seg_width.currentData())),
                                 calibrate_full=self.seg_cal_full.isChecked())

            def job(task: TaskWorker):
                return train_segmenter(recs, cfg, out_dir, name, progress=task.report, should_stop=task.stopped,
                                       on_epoch=task.epoch, log=task.log, on_batch=task.batch,
                                       init_from=ckpt if mode == "finetune" else None,
                                       resume_from=os.path.dirname(ckpt) if mode == "resume" else None, meta=meta)
            n_epochs = cfg.epochs
        else:
            cfg = disco.DiscoConfig(arch=self.disco_arch.currentData(), method=self.disco_method.currentData(),
                                    n_epochs=self.disco_epochs.value(), lr=self.disco_lr.value(),
                                    batch_size=self.disco_batch.value(), optimizer=self.disco_opt.currentText(),
                                    scale=self.disco_scale.isChecked(), outlier_filter=self.disco_outlier.isChecked(),
                                    scope=self.disco_scope.value())

            def job(task: TaskWorker):
                best = {"loss": float("inf"), "epoch": 0}

                def on_epoch(r):
                    if r["val_loss"] < best["loss"]:
                        best.update(loss=r["val_loss"], epoch=r["epoch"])
                    task.epoch({"epoch": r["epoch"], "train_loss": r["train_loss"], "val_loss": r["val_loss"],
                                "best_epoch": best["epoch"], "val_acc": r["val_acc"]})
                return disco.train_disco_run(recs, cfg, out_dir, name, progress=task.report, should_stop=task.stopped,
                                             on_epoch=on_epoch, log=task.log, on_batch=task.batch,
                                             init_from=ckpt if mode == "finetune" else None, meta=meta)
            n_epochs = cfg.n_epochs

        self._train_history = []
        self.monitor.reset(n_epochs, f"{self.model_kind.currentText().split(' (')[0]} — preparing data…")
        verb = {"scratch": "Training", "finetune": "Fine-tuning", "resume": "Resuming"}[mode]
        self.log(f"{verb} {self.model_kind.currentText().split(' (')[0]} on {len(recs)} recordings…")
        w = TaskWorker(job, "train", self, keep_result_on_stop=True)
        w.batch_done.connect(self.monitor.add_batch)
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
        if "val_overlap" in row:
            summary = (f"validation overlap {row['val_overlap'] * 100:.1f}%   ·   macro F1 {row['val_macro_f1'] * 100:.1f}%"
                       f"   ·   event F1@0.5 {row['val_event_f1_50'] * 100:.1f}%")
        else:
            summary = f"validation window accuracy {row.get('val_acc', 0) * 100:.1f}%"
        self.monitor.add_epoch(row["epoch"], row["train_loss"], row.get("val_loss"), row.get("best_epoch"), summary)

    def _on_train_done(self, result):
        path, summary = result
        self.train_progress.setValue(1000)
        stopped = getattr(self, "_train_worker", None) is not None and self._train_worker.stopped()
        vm = summary.get("val_metrics") or {}
        if vm:
            msg = (f"{'Stopped' if stopped else 'Done'} — best epoch {summary.get('best_epoch')}: val overlap {vm.get('overlap_rate', 0) * 100:.1f}%, "
                   f"macro F1 {vm.get('macro_f1', 0) * 100:.1f}%, event F1@50 {vm.get('event_f1_50', 0) * 100:.1f}%")
        else:
            ts = summary.get("test_score", {})
            msg = f"Done — test windows: accuracy {ts.get('accuracy', '?')}%, macro F1 {ts.get('f1', '?')}%"
        self.train_status.setText(msg)
        self.log(msg + f"\nSaved to {summary.get('run_dir')}")
        self.refresh_models(select=path)
        self._refresh_start_options()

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

    def _merge_predictions(self, new: List[AnnotationPoint], lo: float, hi: float) -> List[AnnotationPoint]:
        """Replace predictions inside [lo, hi) and keep those made on other hours.
        End markers delimit predicted stretches, so unpredicted hours stay blank."""
        keep = [p for p in self.pred if p.time_sec < lo - 1e-6 or p.time_sec > hi + 1e-6]
        merged = sorted(keep + list(new), key=lambda p: (p.time_sec, p.is_end))
        out: List[AnnotationPoint] = []
        for p in merged:
            if out and abs(out[-1].time_sec - p.time_sec) < 1e-6:
                if out[-1].is_end and not p.is_end:   # stretch ends exactly where the next begins
                    out[-1] = p
                continue
            out.append(p)
        return out

    def _on_predicted(self, dense: np.ndarray, label: str, voltage: np.ndarray, t0: float):
        new = dense_to_points(dense, voltage, fs=self.fs, t0=t0)
        self.pred = self._merge_predictions(new, t0, t0 + len(voltage) / self.fs)
        self.pred_dirty = True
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
        folder = QFileDialog.getExistingDirectory(self, "Folder of recordings to predict (subfolders included)", self.data_dir)
        if not folder:
            return
        recs = discover_recordings(folder, require_ana=False, recursive=True)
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
