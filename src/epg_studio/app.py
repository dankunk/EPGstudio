"""EPG Studio main window: layout wiring, menus, worker registry and thin controller delegation."""
from __future__ import annotations

import json
import os
import sys
import threading
from collections import OrderedDict
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch  # Import torch before PyQt6 on Windows to avoid DLL loader conflicts
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QAction, QActionGroup, QGuiApplication, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import __version__, disco, theme
from .decoding import DecoderConfig
from .epg_io import (
    END_CODES,
    AnnotationPoint,
    Recording,
    default_end_code,
    end_waveform,
    set_waveforms,
    waveforms,
)
from .inference import PredictorCache
from .settings_dialog import WaveformSettingsDialog, key_text, load_waveforms, save_waveforms
from .ui_controllers import (
    SPEC_MAX_SEC,
    UNDO_LIMIT,
    AnnotationController,
    PlotViewportController,
    WorkflowController,
)
from .widgets import (
    AnnotationTableModel,
    AnnotationTableView,
    MarkerLayer,
    SegmentBand,
    TimeDelegate,
    TrainingMonitor,
    WaveformDelegate,
    WheelGuard,
    add_step_buttons,
)
from .workers import TaskWorker

APP_NAME = "EPG Studio"
APP_USER_MODEL_ID = "NalamLab.EPGStudio"
_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def load_app_icon() -> QIcon:
    """Load the multi-resolution EPG Studio window/taskbar icon."""
    icon = QIcon()
    for fname in ("epg_studio.ico", "epg_studio.png"):
        p = os.path.join(_ASSETS_DIR, fname)
        if os.path.isfile(p):
            icon.addFile(p)
    return icon
# Fixed time windows (seconds) offered in the toolbar; None = whole recording
X_WINDOWS = [
    (5, "5 s"),
    (10, "10 s"),
    (15, "15 s"),
    (30, "30 s"),
    (60, "1 min"),
    (120, "2 min"),
    (300, "5 min"),
    (600, "10 min"),
    (1800, "30 min"),
    (3600, "1 h"),
    (None, "Whole recording"),
]


def _hline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    return theme.set_role(f, "hline")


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
        self.fs: float = float(self.settings.value("fs", 100.0))
        self.stitch: bool = self.settings.value("stitch", True, type=bool)
        self.insert_at_cursor: bool = self.settings.value("insert_at_cursor", True, type=bool)
        self.data_dir: str = self.settings.value("data_dir", os.path.join(os.getcwd(), "epgData"))
        self.models_dir: str = self.settings.value("models_dir", os.path.join(os.getcwd(), "models"))
        self.theme_mode: str = str(self.settings.value("theme", theme.current_theme()) or "dark").lower()
        if self.theme_mode not in ("dark", "light"):
            self.theme_mode = "dark"
        app_inst = QApplication.instance()
        if app_inst is not None and theme.current_theme() != self.theme_mode:
            theme.apply_theme(app_inst, self.theme_mode)

        # recording state
        self.file_path = ""
        self.hour_paths: List[str] = []
        self.hour_starts: List[float] = []
        self.hour_idx = 0
        self.t = np.zeros(0)
        self.v = np.zeros(0, dtype=np.float32)
        self.t0 = 0.0
        self.t_end = 0.0

        # annotation state
        self.manual: List[AnnotationPoint] = []
        self.pred: List[AnnotationPoint] = []
        self.pred_label = ""
        self.pred_path = ""
        self.pred_dirty = False
        self.ana_path = ""
        self.ana_encoding = "utf-8"
        self.ana_end_code = default_end_code()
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
        self._manual_times: List[float] = []
        self._pred_times: List[float] = []

        # workers, caches & in-memory dataset filter state
        self.workers: set = set()
        self._scan_gen: int = 0
        self._scan_worker: Optional[TaskWorker] = None
        self._last_scan = None
        self._last_scan_key: Optional[tuple] = None
        self._load_gen: int = 0
        self._load_worker: Optional[TaskWorker] = None
        self._spec_gen: int = 0
        self._spec_worker: Optional[TaskWorker] = None
        self._spec_cache: OrderedDict = OrderedDict()
        self._spec_power_dlg = None
        self._nav_buttons: List[QToolButton] = []

        self._predictor_lock = threading.RLock()
        self._predictor_cache = PredictorCache(max_entries=1)
        self._predictor = None
        self._predictor_path = ""
        self._train_history: List[dict] = []
        self._excluded_datasets: set[str] = set()
        self._excluded_names: set[str] = set()
        self._excluded_uids: set[str] = set()

        # controllers
        self.plot_ctrl = PlotViewportController(self)
        self.ann_ctrl = AnnotationController(self)
        self.workflow_ctrl = WorkflowController(self)

        self.setWindowTitle(APP_NAME)
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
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
        self.refresh_tracks()
        self.refresh_dataset_summary()
        self.refresh_models()
        self._refresh_start_options()
        self._update_enabled()
        from .decoding import FAST_DECODER

        if not FAST_DECODER:
            self.log(
                "Note: numba is not installed, so decoding runs about 25x slower. "
                "Install it with `uv add numba` (or `pip install numba`)."
            )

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
        self.overview_curve = self.overview.plot(pen=pg.mkPen(theme.OVERVIEW_TRACE_COLOR, width=1))
        self.overview_band = SegmentBand(y_frac=(0.0, 0.16), alpha=255)
        self.overview.addItem(self.overview_band, ignoreBounds=True)
        self.region = pg.LinearRegionItem(
            [0, 60], brush=pg.mkBrush(*theme.REGION_BRUSH), pen=pg.mkPen(theme.ACCENT, width=1)
        )
        self.region.setZValue(10)
        self.overview.addItem(self.region, ignoreBounds=True)
        self.region.sigRegionChanged.connect(self._on_region_changed)
        self.overview.scene().sigMouseClicked.connect(self._on_overview_clicked)
        self.splitter.addWidget(self.overview)

        # main trace + y scrollbar + x scrollbar + navigation controls
        main_box = QWidget()
        mv = QVBoxLayout(main_box)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(2)
        hl = QHBoxLayout()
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
        self.curve = self.plot.plot(pen=pg.mkPen(theme.TRACE_COLOR, width=1))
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

        self.hover_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(theme.HOVER_LINE_COLOR, width=1, style=Qt.PenStyle.DashLine),
        )
        self.cursor_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(theme.ACCENT, width=1.5),
            label="",
            labelOpts={"position": 0.9, "color": theme.ACCENT, "fill": theme.LABEL_FILL},
        )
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
        mv.addLayout(hl, 1)

        self.x_scroll = QScrollBar(Qt.Orientation.Horizontal)
        self.x_scroll.setRange(0, 0)
        self.x_scroll.setEnabled(False)
        self.x_scroll.setToolTip("Scroll horizontally along the recording")
        self.x_scroll.valueChanged.connect(self._on_x_scroll)
        mv.addWidget(self.x_scroll)

        nav_bar = QFrame()
        theme.set_role(nav_bar, "navbar")
        nl = QHBoxLayout(nav_bar)
        nl.setContentsMargins(6, 3, 6, 3)
        nl.setSpacing(4)

        def _nav_btn(text: str, tip: str, slot, repeat: bool = False, requires_signal: bool = True) -> QToolButton:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            theme.set_role(b, "nav")
            if repeat:
                b.setAutoRepeat(True)
                b.setAutoRepeatDelay(300)
                b.setAutoRepeatInterval(75)
            b.clicked.connect(slot)
            if requires_signal:
                self._nav_buttons.append(b)
            return b

        def _nav_sep() -> QFrame:
            sep = QFrame()
            sep.setFrameShape(QFrame.Shape.VLine)
            return theme.set_role(sep, "hline")

        nl.addWidget(_muted("Pan"))
        self.btn_pan_prev_win = _nav_btn("«", "Previous full window  (PgUp)", lambda: self.pan(-1.0), repeat=True)
        self.btn_pan_left = _nav_btn("‹", "Pan left  (←)", lambda: self.pan(-0.5), repeat=True)
        self.btn_pan_right = _nav_btn("›", "Pan right  (→)", lambda: self.pan(0.5), repeat=True)
        self.btn_pan_next_win = _nav_btn("»", "Next full window  (PgDown)", lambda: self.pan(1.0), repeat=True)
        for b in (self.btn_pan_prev_win, self.btn_pan_left, self.btn_pan_right, self.btn_pan_next_win):
            nl.addWidget(b)

        nl.addWidget(_nav_sep())
        nl.addWidget(_muted("Zoom X"))
        self.btn_zoom_x_out = _nav_btn("−", "Zoom out time axis  (-)", lambda: self.zoom(2.0), repeat=True)
        self.btn_zoom_x_in = _nav_btn("+", "Zoom in time axis  (=)", lambda: self.zoom(0.5), repeat=True)
        for b in (self.btn_zoom_x_out, self.btn_zoom_x_in):
            nl.addWidget(b)

        nl.addWidget(_nav_sep())
        nl.addWidget(_muted("Voltage"))
        self.btn_pan_y_up = _nav_btn("↑", "Pan voltage up  (Shift+Wheel)", lambda: self.pan_y(0.25), repeat=True, requires_signal=False)
        self.btn_pan_y_down = _nav_btn("↓", "Pan voltage down  (Shift+Wheel)", lambda: self.pan_y(-0.25), repeat=True, requires_signal=False)
        self.btn_zoom_y_in = _nav_btn("Y+", "Zoom in voltage axis  (Ctrl+Wheel)", lambda: self.zoom_y(0.8), repeat=True, requires_signal=False)
        self.btn_zoom_y_out = _nav_btn("Y−", "Zoom out voltage axis  (Ctrl+Wheel)", lambda: self.zoom_y(1.25), repeat=True, requires_signal=False)
        self.y_span = QDoubleSpinBox()
        self.y_span.setRange(0.01, 100.0)
        self.y_span.setDecimals(2)
        self.y_span.setSingleStep(0.25)
        self.y_span.setPrefix("±")
        self.y_span.setSuffix(" V")
        self.y_span.setValue(self.y_half)
        self.y_span.setMaximumWidth(92)
        self.y_span.setToolTip("Half-height of the voltage window (Ctrl + wheel over the trace)")
        self.y_span.valueChanged.connect(self._on_y_span)
        self.btn_nav_fit_y = _nav_btn("Fit Y", "Fit voltage to visible signal  (F)", self.fit_y)
        for b in (self.btn_pan_y_up, self.btn_pan_y_down, self.btn_zoom_y_in, self.btn_zoom_y_out):
            nl.addWidget(b)
        nl.addWidget(self.y_span)
        nl.addWidget(self.btn_nav_fit_y)

        nl.addWidget(_nav_sep())
        nl.addWidget(_muted("Markers"))
        self.btn_prev_marker = _nav_btn("‹ M", "Previous marker  (Shift+←)", lambda: self.jump_marker(-1))
        self.btn_next_marker = _nav_btn("M ›", "Next marker  (Shift+→)", lambda: self.jump_marker(1))
        nl.addWidget(self.btn_prev_marker)
        nl.addWidget(self.btn_next_marker)
        nl.addStretch(1)
        mv.addWidget(nav_bar)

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
        self.act_prev_hour = QAction(
            "‹ Hour", self, shortcut=QKeySequence("Ctrl+Left"), triggered=lambda: self.step_hour(-1)
        )
        self.act_next_hour = QAction(
            "Hour ›", self, shortcut=QKeySequence("Ctrl+Right"), triggered=lambda: self.step_hour(1)
        )
        tb.addAction(self.act_prev_hour)
        self.hour_label = QLabel("–")
        self.hour_label.setMinimumWidth(70)
        self.hour_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._act_hour_label = tb.addWidget(self.hour_label)
        tb.addAction(self.act_next_hour)
        self._act_hour_sep = tb.addSeparator()
        self._hour_actions = [
            self.act_prev_hour,
            self._act_hour_label,
            self.act_next_hour,
            self._act_hour_sep,
        ]
        self._sync_hour_controls_visibility()
        self.act_fit_y = QAction("Fit Y", self, shortcut=QKeySequence("F"), triggered=self.fit_y)
        self.act_fit_y.setToolTip("Fit the voltage axis to the visible signal  (F)")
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
        self.xwin_combo.setToolTip("Select a time window to snap immediately. Press Snap (or W) later to return to it.")
        self.xwin_combo.activated.connect(self._on_xwin_selected)
        self.xwin_combo.setMaximumWidth(150)
        tb.addWidget(self.xwin_combo)
        self.act_snap = QAction(
            "Snap",
            self,
            shortcut=QKeySequence("W"),
            triggered=lambda: self.set_x_window(self.xwin_combo.currentData()),
        )
        self.act_snap.setToolTip(
            "Re-snap the view to the selected window (W) after zooming around. Anchors on the cursor when it is on "
            "screen. Page Up / Page Down then step one window at a time."
        )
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
        self.act_theme_toggle = QAction(
            "Light mode" if self.theme_mode == "dark" else "Dark mode",
            self,
            triggered=self.toggle_theme,
        )
        self.act_theme_toggle.setToolTip("Switch between Dark and Light mode")
        tb.addAction(self.act_theme_toggle)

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
        m.addAction(
            QAction(
                "Save .ANA as…",
                self,
                shortcut=QKeySequence("Ctrl+Shift+S"),
                triggered=lambda: self.save_ana(ask=True),
            )
        )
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
        self.act_end_mark = QAction(
            f"Mark end of recording (code {default_end_code()})",
            self,
            triggered=lambda: self.set_end_marker(default_end_code()),
        )
        self.act_end_trace = QAction(
            "Mark end at end of trace", self, triggered=lambda: self.set_end_marker(at_trace_end=True)
        )
        for a in (self.act_end_mark, self.act_end_trace):
            e.addAction(a)
        e.addSeparator()
        e.addAction(
            QAction("Copy all predictions to manual", self, triggered=lambda: self.copy_predictions_to_manual(False))
        )
        e.addAction(
            QAction(
                "Copy predictions in visible window to manual",
                self,
                shortcut=QKeySequence("Ctrl+Shift+V"),
                triggered=lambda: self.copy_predictions_to_manual(True),
            )
        )
        e.addAction(QAction("Clear predicted track", self, triggered=self.clear_predictions))
        e.addAction(QAction("Clear manual annotation…", self, triggered=self.clear_manual))
        e.addSeparator()
        e.addAction(QAction("Check annotation rules", self, triggered=self.show_rule_report))

        v = mb.addMenu("&View")
        v.addAction(self.act_fit_y)
        v.addAction(self.act_spec)
        self.act_spec_power = QAction(
            "Spectrogram && Spectral Power…",
            self,
            shortcut=QKeySequence("Ctrl+T"),
            triggered=self.toggle_spectrogram_power,
        )
        self.act_spec_power.setToolTip("Open the spectrogram & spectral power popup window  (Ctrl+T)")
        v.addAction(self.act_spec_power)
        v.addAction(self.dock.toggleViewAction())
        v.addSeparator()
        theme_menu = v.addMenu("Theme")
        theme_group = QActionGroup(self)
        self.act_theme_dark = QAction(
            "Dark mode",
            self,
            checkable=True,
            checked=(self.theme_mode == "dark"),
            triggered=lambda: self.set_theme("dark"),
        )
        self.act_theme_light = QAction(
            "Light mode",
            self,
            checkable=True,
            checked=(self.theme_mode == "light"),
            triggered=lambda: self.set_theme("light"),
        )
        for ta in (self.act_theme_dark, self.act_theme_light):
            theme_group.addAction(ta)
            theme_menu.addAction(ta)
        v.addSeparator()
        for txt, key, fn in [
            ("Previous window", "PgUp", lambda: self.pan(-1.0)),
            ("Next window", "PgDown", lambda: self.pan(1.0)),
            ("Pan left", "Left", lambda: self.pan(-0.5)),
            ("Pan right", "Right", lambda: self.pan(0.5)),
            ("Zoom in", "=", lambda: self.zoom(0.5)),
            ("Zoom out", "-", lambda: self.zoom(2.0)),
            ("Previous marker", "Shift+Left", lambda: self.jump_marker(-1)),
            ("Next marker", "Shift+Right", lambda: self.jump_marker(1)),
        ]:
            a = QAction(txt, self, shortcut=QKeySequence(key), triggered=fn)
            a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.splitter.addAction(a)
            v.addAction(a)
        v.addSeparator()
        v.addAction(QAction("Reset layout", self, triggered=self.reset_layout))

        a_menu = mb.addMenu("&Analysis")
        self.act_feeding_vars = QAction(
            "&Feeding Variables…",
            self,
            shortcut=QKeySequence("Ctrl+Shift+F"),
            triggered=self.open_feeding_variables,
        )
        self.act_feeding_vars.setObjectName("action_feeding_variables")
        self.act_feeding_vars.setToolTip(
            "Compute aphid feeding variables from reviewed annotations, view long/wide tables, and export CSV/XLSX"
        )
        a_menu.addAction(self.act_feeding_vars)

        o = mb.addMenu("&Options")
        g = QActionGroup(self)
        self.act_ins_cursor = QAction(
            "Insert markers at click cursor", self, checkable=True, checked=self.insert_at_cursor
        )
        self.act_ins_mouse = QAction(
            "Insert markers at mouse position", self, checkable=True, checked=not self.insert_at_cursor
        )
        for a in (self.act_ins_cursor, self.act_ins_mouse):
            g.addAction(a)
            o.addAction(a)
        self.act_ins_cursor.toggled.connect(self._on_insert_mode)
        o.addSeparator()
        self.act_stitch = QAction(
            "Stitch hourly files into one trace", self, checkable=True, checked=self.stitch, toggled=self._on_stitch
        )
        o.addAction(self.act_stitch)
        o.addAction(QAction("Sampling rate…", self, triggered=self.set_sampling_rate))
        o.addSeparator()
        o.addAction(
            QAction(
                "Waveforms, keys and colours…",
                self,
                shortcut=QKeySequence("Ctrl+,"),
                triggered=self.edit_waveforms,
            )
        )

        h = mb.addMenu("&Help")
        h.addAction(QAction("Keyboard shortcuts", self, shortcut=QKeySequence("F1"), triggered=self.show_shortcuts))
        h.addSeparator()
        h.addAction(QAction("About EPG Studio…", self, triggered=self.show_about))

        self._rebuild_wave_shortcuts()
        self.addActions([self.act_undo, self.act_redo, self.act_delete, self.act_spec_power])

    def _build_dock(self):
        self.dock = QDockWidget("Workflow", self)
        self.dock.setObjectName("workflow_dock")
        self.dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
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
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        sa.setWidget(w)
        return sa

    def _make_table(self, model: AnnotationTableModel, editable: bool) -> AnnotationTableView:
        t = AnnotationTableView()
        t.setModel(model)
        if editable:
            t.setEditTriggers(
                QAbstractItemView.EditTrigger.DoubleClicked
                | QAbstractItemView.EditTrigger.SelectedClicked
                | QAbstractItemView.EditTrigger.EditKeyPressed
            )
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
        theme.set_role(self.rules_label, "warning-link")
        self.rules_label.clicked.connect(self.show_rule_report)
        ml.addWidget(self.rules_label)
        r1 = QHBoxLayout()
        self.btn_undo = _button("Undo", tip="Ctrl+Z")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_delete = _button("Delete", tip="Delete the selected marker (Del)")
        self.btn_delete.clicked.connect(self.delete_selected)
        b_load = _button("Load…", tip="Load a manual .ANA file")
        b_load.clicked.connect(self.load_ana_dialog)
        r1.addWidget(self.btn_undo)
        r1.addWidget(self.btn_delete)
        r1.addStretch(1)
        r1.addWidget(b_load)
        ml.addLayout(r1)
        r2 = QHBoxLayout()
        b_save = _button("Save manual .ANA", "primary", "Ctrl+S")
        b_save.clicked.connect(self.save_ana)
        b_saveas = _button("Save as…", tip="Ctrl+Shift+S")
        b_saveas.clicked.connect(lambda: self.save_ana(ask=True))
        r2.addWidget(b_save, 1)
        r2.addWidget(b_saveas)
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
        self.btn_copy_all = _button(
            "Copy all to manual",
            "primary",
            "Replace the manual track with the predictions over the predicted span, then "
            "correct it in the Manual tab (Ctrl+Z undoes)",
        )
        self.btn_copy_all.clicked.connect(lambda: self.copy_predictions_to_manual(window_only=False))
        self.btn_copy_view = _button(
            "Copy visible window",
            tip="Replace only the manual markers inside the time window on screen",
        )
        self.btn_copy_view.clicked.connect(lambda: self.copy_predictions_to_manual(window_only=True))
        r3.addWidget(self.btn_copy_all, 1)
        r3.addWidget(self.btn_copy_view, 1)
        pl.addLayout(r3)
        r4 = QHBoxLayout()
        self.btn_save_pred = _button(
            "Save predictions",
            tip="Saved as <recording>_pred.ANA so it is never mistaken for a corrected annotation",
        )
        self.btn_save_pred.clicked.connect(self.save_pred_ana)
        b_lp = _button("Load…", tip="Load a predicted .ANA file")
        b_lp.clicked.connect(self.load_pred_dialog)
        self.btn_clear_pred = _button("Clear")
        self.btn_clear_pred.clicked.connect(self.clear_predictions)
        r4.addWidget(self.btn_save_pred, 1)
        r4.addWidget(b_lp)
        r4.addWidget(self.btn_clear_pred)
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
        try:
            folders = json.loads(self.settings.value("train_folders", "[]")) or []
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
        self.data_recursive.setToolTip(
            "Search every folder below the listed ones. Annotations are matched next to the "
            "recordings, in a sibling <folder>_ANA folder, in an ANA subfolder, or in an "
            "<ancestor>_ANA folder up to two levels above."
        )
        self.data_recursive.toggled.connect(self.refresh_dataset_summary)
        r.addWidget(b_add)
        r.addWidget(b_rm)
        r.addStretch(1)
        f.addRow("", r)
        f.addRow("", self.data_recursive)

        self.data_summary = _muted("")
        self.data_details_btn = QPushButton("Show matched files / export…")
        self.data_details_btn.setFlat(True)
        theme.set_role(self.data_details_btn, "accent-link")
        self.data_details_btn.clicked.connect(self.show_dataset_details)
        self.filter_summary = _muted("Subset filter: all recordings included")
        f_btns = QHBoxLayout()
        f_btns.setContentsMargins(0, 0, 0, 0)
        self.btn_dataset_filter = _button(
            "Include / Exclude…",
            tip="Include or exclude datasets/recordings in memory for training and evaluation (never modifies files on disk)",
        )
        self.btn_dataset_filter.clicked.connect(self.open_dataset_filter)
        self.btn_reset_filter = _button("Reset")
        self.btn_reset_filter.clicked.connect(self.reset_dataset_filter)
        f_btns.addWidget(self.btn_dataset_filter)
        f_btns.addWidget(self.btn_reset_filter)
        f_btns.addStretch(1)

        sv = QVBoxLayout()
        sv.setSpacing(2)
        sv.addWidget(self.data_summary)
        sv.addWidget(self.data_details_btn)
        sv.addWidget(self.filter_summary)
        sv.addLayout(f_btns)
        f.addRow("", sv)

        self.models_edit = QLineEdit(self.models_dir)
        self.models_edit.editingFinished.connect(self._on_models_dir_edited)
        b2 = _button("Browse…")
        b2.clicked.connect(self.browse_models_dir)
        r2 = QHBoxLayout()
        r2.addWidget(self.models_edit, 1)
        r2.addWidget(b2)
        f.addRow("Save models to", r2)
        self.run_name = QLineEdit("epg_model")
        f.addRow("Run name", self.run_name)
        lay.addWidget(g)

        g2 = QGroupBox("Model")
        v2 = QVBoxLayout(g2)
        self.model_kind = QComboBox()
        self.model_kind.addItem("Context segmenter (recommended)", "segmenter")
        self.model_kind.addItem("DiscoEPG baseline (sliding windows)", "disco")
        self.model_kind.currentIndexChanged.connect(
            lambda i: (self.model_stack.setCurrentIndex(i), self._refresh_start_options())
        )
        v2.addWidget(self.model_kind)
        sf = QFormLayout()
        sf.setContentsMargins(0, 4, 0, 0)
        self.start_mode = QComboBox()
        self.start_mode.addItem("From scratch", "scratch")
        self.start_mode.addItem("Fine-tune from a checkpoint", "finetune")
        self.start_mode.addItem("Resume a stopped run", "resume")
        self.start_mode.setToolTip(
            "Fine-tune: new run that starts from a checkpoint's weights (any data).\n"
            "Resume: continue a run where it stopped, with its own data, split and settings."
        )
        self.start_mode.currentIndexChanged.connect(self._refresh_start_options)
        sf.addRow("Start", self.start_mode)
        rr = QHBoxLayout()
        self.start_ckpt = QComboBox()
        self.start_ckpt.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.start_ckpt.setMinimumContentsLength(10)
        self.start_ckpt.currentIndexChanged.connect(self._on_start_ckpt_changed)
        self.start_browse = _button("Browse…")
        self.start_browse.clicked.connect(self._browse_start_ckpt)
        rr.addWidget(self.start_ckpt, 1)
        rr.addWidget(self.start_browse)
        self.start_ckpt_row = QWidget()
        self.start_ckpt_row.setLayout(rr)
        rr.setContentsMargins(0, 0, 0, 0)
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
        info = _muted(
            "Frame-level model (0.25 s) with ±15 s local and 30 min recurrent context, decoded with the "
            "EPG transition grammar and minimum bout lengths learned from your annotations."
        )
        f.addRow(info)
        self.seg_epochs = QSpinBox()
        self.seg_epochs.setRange(1, 500)
        self.seg_epochs.setValue(40)
        self.seg_batch = QSpinBox()
        self.seg_batch.setRange(1, 64)
        self.seg_batch.setValue(8)
        self.seg_crop = QDoubleSpinBox()
        self.seg_crop.setRange(2, 60)
        self.seg_crop.setValue(15)
        self.seg_crop.setSuffix(" min")
        self.seg_lr = QDoubleSpinBox()
        self.seg_lr.setDecimals(4)
        self.seg_lr.setRange(1e-4, 1e-2)
        self.seg_lr.setSingleStep(5e-4)
        self.seg_lr.setValue(2e-3)
        self.seg_split = QComboBox()
        self.seg_split.addItem("Hold out whole recordings", "recording")
        self.seg_split.addItem("Hold out a block of each recording", "block")
        self.seg_val = QDoubleSpinBox()
        self.seg_val.setRange(0.05, 0.5)
        self.seg_val.setSingleStep(0.05)
        self.seg_val.setValue(0.2)
        self.seg_patience = QSpinBox()
        self.seg_patience.setRange(0, 100)
        self.seg_patience.setValue(10)
        self.seg_width = QComboBox()
        for wv in (32, 48, 64, 96, 128):
            self.seg_width.addItem(str(wv), wv)
        self.seg_width.setCurrentIndex(2)
        self.seg_rare = QDoubleSpinBox()
        self.seg_rare.setRange(0, 1)
        self.seg_rare.setSingleStep(0.1)
        self.seg_rare.setValue(0.5)
        self.seg_seed = QSpinBox()
        self.seg_seed.setRange(0, 99999)
        self.seg_seed.setValue(42)
        r1 = QHBoxLayout()
        r1.addWidget(self.seg_epochs)
        r1.addWidget(QLabel("Batch"))
        r1.addWidget(self.seg_batch)
        f.addRow("Epochs", r1)
        r2 = QHBoxLayout()
        r2.addWidget(self.seg_crop)
        r2.addWidget(QLabel("LR"))
        r2.addWidget(self.seg_lr)
        f.addRow("Crop length", r2)
        f.addRow("Validation", self.seg_split)
        r3 = QHBoxLayout()
        r3.addWidget(self.seg_val)
        r3.addWidget(QLabel("Patience"))
        r3.addWidget(self.seg_patience)
        f.addRow("Val fraction", r3)
        r4 = QHBoxLayout()
        r4.addWidget(self.seg_width)
        r4.addWidget(QLabel("Rare-class crops"))
        r4.addWidget(self.seg_rare)
        f.addRow("Width", r4)
        f.addRow("Seed", self.seg_seed)
        self.seg_cal_full = QCheckBox("Calibrate decoder on all validation data")
        self.seg_cal_full.setToolTip(
            "By default the decoder is calibrated on the same validation sample used each "
            "epoch (up to 12 h, spread across all validation recordings), reusing the "
            "network output of the best epoch, which makes it nearly instant. Tick this to "
            "re-run the network on every validation recording instead (slower)."
        )
        f.addRow("", self.seg_cal_full)
        return w

    def _disco_options(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(0, 6, 0, 0)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.addRow(
            _muted(
                "Port of DiscoEPG (Dinh et al. 2025): independent 10.24 s windows, MinMax scaling, "
                "stratified window split 70/20/10, Adam + NLL loss. Defaults match the reference configs."
            )
        )
        self.disco_arch = QComboBox()
        for k in ("resnet", "cnn1d", "mlp", "cnn2d"):
            self.disco_arch.addItem(disco.ARCH_LABELS[k], k)
        self.disco_method = QComboBox()
        self.disco_arch.currentIndexChanged.connect(self._sync_disco_methods)
        self.disco_epochs = QSpinBox()
        self.disco_epochs.setRange(1, 500)
        self.disco_epochs.setValue(50)
        self.disco_lr = QDoubleSpinBox()
        self.disco_lr.setDecimals(5)
        self.disco_lr.setRange(1e-5, 1e-1)
        self.disco_lr.setSingleStep(1e-4)
        self.disco_lr.setValue(1e-4)
        self.disco_batch = QSpinBox()
        self.disco_batch.setRange(8, 4096)
        self.disco_batch.setValue(256)
        self.disco_opt = QComboBox()
        self.disco_opt.addItems(["Adam", "SGD"])
        self.disco_scale = QCheckBox("MinMax scale recording")
        self.disco_scale.setChecked(True)
        self.disco_outlier = QCheckBox("Quantile outlier filter")
        self.disco_scope = QSpinBox()
        self.disco_scope.setRange(1, 16)
        self.disco_scope.setValue(1)
        self.disco_scope.setToolTip("Test-time hop = 1024 / scope (reference default 1)")
        r = QHBoxLayout()
        r.addWidget(self.disco_arch, 1)
        r.addWidget(self.disco_method, 1)
        f.addRow("Network / features", r)
        r2 = QHBoxLayout()
        r2.addWidget(self.disco_epochs)
        r2.addWidget(QLabel("LR"))
        r2.addWidget(self.disco_lr)
        f.addRow("Epochs", r2)
        r3 = QHBoxLayout()
        r3.addWidget(self.disco_batch)
        r3.addWidget(QLabel("Optimizer"))
        r3.addWidget(self.disco_opt)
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
        self.dec_duration = QDoubleSpinBox()
        self.dec_duration.setRange(0.1, 4.0)
        self.dec_duration.setSingleStep(0.25)
        self.dec_duration.setValue(1.0)
        self.dec_duration.setToolTip(
            "Scales the minimum bout lengths learned from training data. Higher = fewer, longer bouts."
        )
        self.dec_prior = QDoubleSpinBox()
        self.dec_prior.setRange(0.0, 1.0)
        self.dec_prior.setSingleStep(0.25)
        self.dec_prior.setValue(0.5)
        self.dec_prior.setToolTip("How strongly to correct for class frequency during training (0 = off).")
        self.dec_switch = QDoubleSpinBox()
        self.dec_switch.setRange(0.0, 20.0)
        self.dec_switch.setSingleStep(1.0)
        self.dec_switch.setValue(0.0)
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
        r2 = QHBoxLayout()
        r2.addWidget(self.btn_batch, 1)
        r2.addWidget(self.btn_cancel)
        lay.addLayout(r2)
        lay.addWidget(self.btn_eval)

        self.eval_use_filter = QCheckBox("Apply Train dataset/recording filter")
        self.eval_use_filter.setChecked(True)
        self.eval_filter_btn = _button(
            "Subset…", tip="Configure in-memory dataset/recording inclusion/exclusion"
        )
        self.eval_filter_btn.clicked.connect(self.open_dataset_filter)
        eval_row = QHBoxLayout()
        eval_row.addWidget(self.eval_use_filter, 1)
        eval_row.addWidget(self.eval_filter_btn)
        lay.addLayout(eval_row)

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
        if state is None:
            QTimer.singleShot(0, self._resize_dock_default)

    @pyqtSlot()
    def _resize_dock_default(self):
        self.resizeDocks([self.dock], [max(390, int(self.width() * 0.28))], Qt.Orientation.Horizontal)

    def reset_layout(self):
        self.dock.setFloating(False)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.show()
        self.resizeDocks([self.dock], [max(390, int(self.width() * 0.28))], Qt.Orientation.Horizontal)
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
        for b in self._nav_buttons:
            b.setEnabled(has)
        self.act_undo.setEnabled(bool(self.undo_stack))
        self.btn_undo.setEnabled(bool(self.undo_stack))
        self.act_redo.setEnabled(bool(self.redo_stack))
        for ctrl in (
            getattr(self, "act_end_mark", None),
            getattr(self, "act_end_trace", None),
        ):
            if ctrl is not None:
                ctrl.setEnabled(has)
        if hasattr(self, "act_end_mark"):
            ew = end_waveform()
            ek = key_text(ew.key)
            self.act_end_mark.setText(
                f"Mark end of recording (code {ew.code})" + (f"  [{ek}]" if ek else "")
            )
        if hasattr(self, "btn_end_trace"):
            scope = "currently loaded hour" if (not self.stitch and len(self.hour_paths) > 1) else "loaded recording"
            self.btn_end_trace.setToolTip(
                f"Place {end_waveform().name} (code {self.ana_end_code}) at the end of the {scope}"
            )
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
        worker.finished.connect(self._on_worker_finished)
        worker.start()
        self._update_enabled()

    @pyqtSlot()
    def _on_worker_finished(self):
        w = self.sender()
        if isinstance(w, TaskWorker):
            self._worker_finished(w)

    def _worker_finished(self, w: TaskWorker):
        self.workers.discard(w)
        if self._scan_worker is w:
            self._scan_worker = None
        if self._load_worker is w:
            self._load_worker = None
        if self._spec_worker is w:
            self._spec_worker = None
        w.deleteLater()
        self._update_enabled()

    # ------------------------------------------------------------------ waveform settings & options
    def _rebuild_wave_buttons(self):
        while self.wave_grid.count():
            item = self.wave_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        shown = [w for w in waveforms() if w.button]
        total = len(shown) + 1  # include unified Trace end button in the same grid
        cols = 4 if total <= 12 else 5
        self.btn_end = None
        for i, w in enumerate(shown):
            k = key_text(w.key)
            if w.code in END_CODES:
                tip = (
                    f"Mark {w.desc.lower() if w.desc else 'end of recording'} ({w.name}) at the cursor"
                    + (f"  —  key {k}" if k else "")
                    + f"\nStylet+ code {w.code} (change code/key/colour in Options → Waveforms, keys and colours)"
                )
            else:
                tip = (
                    f"Insert {w.name} ({w.desc or 'code ' + str(w.code)}) at the cursor"
                    + (f"  —  key {k}" if k else "")
                    + f"\nStylet+ code {w.code}"
                )
            b = _button(f"{k}  {w.name}" if k else w.name, "wave", tip)
            b.setStyleSheet(f"QPushButton {{ border-left: 4px solid {w.color}; }}")
            b.clicked.connect(lambda _c=False, c=w.code: self.insert_marker(c))
            if w.code in END_CODES and self.btn_end is None:
                self.btn_end = b
            self.wave_grid.addWidget(b, i // cols, i % cols)

        ew = end_waveform()
        self.btn_end_trace = _button(
            "⇥ Trace end",
            "wave",
            f"Place {ew.name} (code {self.ana_end_code}) at the end of the loaded recording",
        )
        self.btn_end_trace.setStyleSheet(f"QPushButton {{ border-left: 4px solid {ew.color}; }}")
        self.btn_end_trace.clicked.connect(lambda: self.set_end_marker(at_trace_end=True))
        idx = len(shown)
        self.wave_grid.addWidget(self.btn_end_trace, idx // cols, idx % cols)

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
            QMessageBox.information(
                self,
                "Codes still in use",
                "These codes are in the current annotation but no longer defined; they are kept "
                f"as-is and shown in grey: {', '.join(map(str, removed))}",
            )
        set_waveforms(dlg.result_defs)
        save_waveforms(self.settings, dlg.result_defs)
        if not any(p.is_end for p in self.manual):
            self.ana_end_code = default_end_code()
        self._rebuild_wave_buttons()
        self._rebuild_wave_shortcuts()
        self.refresh_tracks()
        self.table.fit_columns(force=False)
        self.pred_table.fit_columns(force=False)
        self.statusBar().showMessage("Waveform settings saved", 4000)

    def _on_insert_mode(self, at_cursor: bool):
        self.insert_at_cursor = at_cursor
        self.settings.setValue("insert_at_cursor", at_cursor)

    def _sync_hour_controls_visibility(self):
        show = not self.stitch
        for a in getattr(self, "_hour_actions", ()):
            a.setVisible(show)

    def _on_stitch(self, on: bool):
        self.stitch = on
        self.settings.setValue("stitch", on)
        self._sync_hour_controls_visibility()
        if self.file_path:
            self.open_recording(self.file_path, keep_annotations=True)

    def set_sampling_rate(self):
        val, ok = QInputDialog.getDouble(
            self,
            "Sampling rate",
            "Recording sampling rate (Hz).\nBoth model families expect 100 Hz.",
            float(self.fs),
            0.1,
            100000.0,
            2,
        )
        if ok and val != self.fs:
            self.fs = float(val)
            self.settings.setValue("fs", float(val))
            if self.file_path:
                self.open_recording(self.file_path, keep_annotations=True)

    def show_shortcuts(self):
        keyed = ", ".join(f"{key_text(w.key)} {w.name}" for w in waveforms() if w.key)
        rows = [
            ("Waveform keys", f"{keyed}  (change in Options → Waveforms, keys and colours)"),
            ("Click", "Place the cursor"),
            ("Drag marker", "Move a transition"),
            ("Right-click marker", "Change code / delete"),
            ("Del / Backspace", "Delete selected marker"),
            ("Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y", "Undo / redo"),
            ("Wheel", "Zoom time"),
            ("Shift+wheel", "Pan voltage"),
            ("Ctrl+wheel", "Zoom voltage"),
            ("← / →", "Pan half a window"),
            ("Page Up / Down", "Previous / next full window"),
            ("Shift+← / →", "Previous / next marker"),
            ("= / -", "Zoom in / out"),
            ("F", "Fit voltage axis"),
            ("W", "Snap to the selected time window"),
            ("Ctrl+← / →", "Previous / next hour"),
            ("Ctrl+O", "Open recording"),
            ("Ctrl+S / Ctrl+Shift+S", "Save .ANA / Save .ANA as…"),
            ("Ctrl+Shift+V", "Copy predictions in visible window to manual"),
            ("Ctrl+T", "Spectrogram & Spectral Power popup"),
            ("Ctrl+Shift+F", "Feeding Variables…"),
            ("Ctrl+,", "Waveforms, keys and colours…"),
        ]
        html = "<table cellspacing='6'>" + "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in rows) + "</table>"
        QMessageBox.information(self, "Keyboard shortcuts", html)

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle(f"About {APP_NAME}")
        icon = load_app_icon()
        if not icon.isNull():
            box.setIconPixmap(icon.pixmap(64, 64))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            f"<h3>{APP_NAME} v{__version__} (Alpha)</h3>"
            "<p>PyQt6 / PyQtGraph desktop application and PyTorch pipeline for annotating, "
            "training, evaluating, predicting, and quantifying Electrical Penetration Graph (EPG) recordings.</p>"
            "<p><b>Alpha notice:</b> Pre-1.0 release. Always back up raw recordings and <code>.ANA</code> "
            "annotations, work on copies, and review AI predictions manually before analysis.</p>"
            "<p>Released under the MIT License · Copyright (c) 2026 Daniel Kunk<br>"
            "<a href='https://github.com/dankunk/EPGstudio'>https://github.com/dankunk/EPGstudio</a></p>"
        )
        box.exec()

    # ------------------------------------------------------------------ theme & spectrogram popup
    def toggle_spectrogram_power(self):
        if self._spec_power_dlg is None:
            from .spectrogram_dialog import SpectrogramPowerDialog

            self._spec_power_dlg = SpectrogramPowerDialog(self)
        if self._spec_power_dlg.isVisible() and self._spec_power_dlg.isActiveWindow():
            self._spec_power_dlg.hide()
            return
        self._spec_power_dlg.show()
        self._spec_power_dlg.raise_()
        self._spec_power_dlg.activateWindow()
        self._spec_power_dlg.refresh()

    def toggle_theme(self):
        self.set_theme("light" if self.theme_mode == "dark" else "dark")

    def set_theme(self, mode: str):
        key = "light" if str(mode).lower() == "light" else "dark"
        self.theme_mode = key
        self.settings.setValue("theme", key)
        app = QApplication.instance()
        if app is not None:
            theme.apply_theme(app, key)
        if hasattr(self, "act_theme_dark"):
            self.act_theme_dark.setChecked(key == "dark")
        if hasattr(self, "act_theme_light"):
            self.act_theme_light.setChecked(key == "light")
        if hasattr(self, "act_theme_toggle"):
            self.act_theme_toggle.setText("Light mode" if key == "dark" else "Dark mode")
        self._apply_plot_theme()

    def _apply_plot_theme(self):
        theme.style_plot(self.overview)
        self.overview.getPlotItem().showGrid(x=False, y=False)
        self.overview_curve.setPen(pg.mkPen(theme.OVERVIEW_TRACE_COLOR, width=1))
        self.region.setBrush(pg.mkBrush(*theme.REGION_BRUSH))
        for line in self.region.lines:
            line.setPen(pg.mkPen(theme.ACCENT, width=1))

        theme.style_plot(self.plot)
        self.curve.setPen(pg.mkPen(theme.TRACE_COLOR, width=1))
        self.hover_line.setPen(pg.mkPen(theme.HOVER_LINE_COLOR, width=1, style=Qt.PenStyle.DashLine))
        self.cursor_line.setPen(pg.mkPen(theme.ACCENT, width=1.5))
        self.cursor_line.label.setColor(theme.ACCENT)
        self.cursor_line.label.fill = pg.mkBrush(*theme.LABEL_FILL)
        self.cursor_line.label.update()
        self.manual_markers.update()
        self.pred_markers.update()

        theme.style_plot(self.spec)
        self.spec_msg.setColor(theme.MUTED)

        if hasattr(self, "monitor"):
            self.monitor.apply_theme()
        if self._spec_power_dlg is not None:
            self._spec_power_dlg.apply_theme()
        if hasattr(self, "table"):
            self.table.fit_columns(force=False)
        if hasattr(self, "pred_table"):
            self.pred_table.fit_columns(force=False)

    # ------------------------------------------------------------------ forwarding slots / API
    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        handled = self.plot_ctrl.handle_viewport_event(obj, ev)
        if handled is not None:
            return handled
        return super().eventFilter(obj, ev)

    # ---- PlotViewportController forwarding
    def _on_region_changed(self):
        self.plot_ctrl._on_region_changed()

    def _on_xrange_changed(self, vb, rng):
        self.plot_ctrl._on_xrange_changed(vb, rng)

    def set_x_window(self, sec: Optional[float]):
        self.plot_ctrl.set_x_window(sec)

    def _on_xwin_selected(self, _idx: int):
        sec = self.xwin_combo.currentData()
        self.settings.setValue("snap_window", sec or "None")
        if self.has_signal():
            self.set_x_window(sec)

    def _sync_xwin_buttons(self, lo: float, hi: float):
        self.plot_ctrl._sync_xwin_buttons(lo, hi)

    def _after_view_change(self, lo: float, hi: float):
        self.plot_ctrl._after_view_change(lo, hi)

    def _on_overview_clicked(self, ev):
        self.plot_ctrl._on_overview_clicked(ev)

    def pan(self, frac: float):
        self.plot_ctrl.pan(frac)

    def zoom(self, factor: float):
        self.plot_ctrl.zoom(factor)

    def jump_marker(self, direction: int):
        self.plot_ctrl.jump_marker(direction)

    def center_on(self, t: float):
        self.plot_ctrl.center_on(t)

    def set_cursor(self, t: float):
        self.plot_ctrl.set_cursor(t)

    def _apply_y(self):
        self.plot_ctrl._apply_y()

    def _on_y_span(self, val: float):
        self.plot_ctrl._on_y_span(val)

    def _on_y_scroll(self, val: int):
        self.plot_ctrl._on_y_scroll(val)

    def _on_x_scroll(self, val: int):
        self.plot_ctrl._on_x_scroll(val)

    def pan_y(self, frac: float):
        self.plot_ctrl.pan_y(frac)

    def zoom_y(self, factor: float):
        self.plot_ctrl.zoom_y(factor)

    def fit_y(self, whole: bool = False):
        self.plot_ctrl.fit_y(whole=whole)

    def _on_mouse_moved(self, evt):
        self.plot_ctrl._on_mouse_moved(evt)

    def _on_plot_clicked(self, ev):
        self.plot_ctrl._on_plot_clicked(ev)

    def _state_at(self, pts: Sequence[AnnotationPoint], t: float) -> str:
        return self.plot_ctrl._state_at(pts, t)

    def _update_cursor_status(self):
        self.plot_ctrl._update_cursor_status()

    def _toggle_spec(self, on: bool):
        self.plot_ctrl._toggle_spec(on)

    def update_spectrogram(self):
        return self.plot_ctrl.update_spectrogram()

    def _on_mode_changed(self):
        self.plot_ctrl._on_mode_changed()

    # ---- AnnotationController forwarding
    def load_ana_dialog(self):
        self.ann_ctrl.load_ana_dialog()

    def load_pred_dialog(self):
        self.ann_ctrl.load_pred_dialog()

    def _end_time(self) -> float:
        return self.ann_ctrl._end_time()

    def save_ana(self, ask: bool = False) -> bool:
        return self.ann_ctrl.save_ana(ask=ask)

    @staticmethod
    def _with_pred_suffix(path: str) -> str:
        return AnnotationController._with_pred_suffix(path)

    def save_pred_ana(self, ask: bool = True) -> bool:
        return self.ann_ctrl.save_pred_ana(ask=ask)

    def _confirm_discard(self) -> bool:
        return self.ann_ctrl._confirm_discard()

    def refresh_tracks(self):
        self.ann_ctrl.refresh_tracks()

    def _snapshot(self):
        return self.ann_ctrl._snapshot()

    def _restore(self, snap):
        self.ann_ctrl._restore(snap)

    def _push_undo(self):
        self.ann_ctrl._push_undo()

    def undo(self):
        self.ann_ctrl.undo()

    def redo(self):
        self.ann_ctrl.redo()

    def insert_marker(self, code: int):
        self.ann_ctrl.insert_marker(code)

    def set_end_marker(self, code: Optional[int] = None, t: Optional[float] = None, at_trace_end: bool = False):
        self.ann_ctrl.set_end_marker(code=code, t=t, at_trace_end=at_trace_end)

    def _select_manual_at(self, t: float):
        self.ann_ctrl._select_manual_at(t)

    def _selected_manual_index(self) -> int:
        return self.ann_ctrl._selected_manual_index()

    def delete_selected(self):
        self.ann_ctrl.delete_selected()

    def _set_code(self, idx: int, code: int):
        self.ann_ctrl._set_code(idx, code)

    def _on_marker_moved(self, mi: int, t: float, finished: bool):
        self.ann_ctrl._on_marker_moved(mi, t, finished)

    def _on_marker_selected(self, mi: int):
        self.ann_ctrl._on_marker_selected(mi)

    def _select_table_row(self, row: int):
        self.ann_ctrl._select_table_row(row)

    def _on_table_row(self, current, prev):
        self.ann_ctrl._on_table_row(current, prev)

    def _on_pred_table_row(self, current, prev):
        self.ann_ctrl._on_pred_table_row(current, prev)

    def _on_table_edit(self, row: int, col: int, value) -> bool:
        return self.ann_ctrl._on_table_edit(row, col, value)

    def _on_ann_tab_changed(self, idx: int):
        self.ann_ctrl._on_ann_tab_changed(idx)

    def _update_track_labels(self):
        self.ann_ctrl._update_track_labels()

    def _code_menu(self, menu, idx: int):
        self.ann_ctrl._code_menu(menu, idx)

    def _delete_index(self, idx: int):
        self.ann_ctrl._delete_index(idx)

    def _marker_menu(self, mi: int, screen_pos):
        self.ann_ctrl._marker_menu(mi, screen_pos)

    def _table_menu(self, pos):
        self.ann_ctrl._table_menu(pos)

    def _pred_table_menu(self, pos):
        self.ann_ctrl._pred_table_menu(pos)

    @staticmethod
    def _state_code_at(pts: Sequence[AnnotationPoint], t: float) -> Optional[int]:
        return AnnotationController._state_code_at(pts, t)

    def copy_predictions_to_manual(self, window_only: bool = False):
        self.ann_ctrl.copy_predictions_to_manual(window_only=window_only)

    def clear_predictions(self):
        self.ann_ctrl.clear_predictions()

    def clear_manual(self, detach: bool = False):
        self.ann_ctrl.clear_manual(detach=detach)

    def show_rule_report(self):
        self.ann_ctrl.show_rule_report()

    # ---- WorkflowController forwarding
    def open_dialog(self):
        self.workflow_ctrl.open_dialog()

    def open_recording(self, path: str, keep_annotations: bool = False):
        return self.workflow_ctrl.open_recording(path, keep_annotations=keep_annotations)

    def step_hour(self, delta: int):
        self.workflow_ctrl.step_hour(delta)

    def _update_hour_label(self):
        self.workflow_ctrl._update_hour_label()

    def train_folders(self) -> List[str]:
        return self.workflow_ctrl.train_folders()

    def _add_folder_item(self, d: str):
        self.workflow_ctrl._add_folder_item(d)

    def browse_data_dir(self):
        self.workflow_ctrl.browse_data_dir()

    def remove_data_dirs(self):
        self.workflow_ctrl.remove_data_dirs()

    def _scan_training_data(self):
        return self.workflow_ctrl._scan_training_data()

    def browse_models_dir(self):
        self.workflow_ctrl.browse_models_dir()

    def _on_models_dir_edited(self):
        self.workflow_ctrl._on_models_dir_edited()

    def refresh_dataset_summary(self):
        return self.workflow_ctrl.refresh_dataset_summary()

    def get_dataset_filter(self):
        return self.workflow_ctrl.get_dataset_filter()

    def set_dataset_filter(
        self,
        exclude_datasets: Optional[Iterable[str]] = None,
        exclude_names: Optional[Iterable[str]] = None,
        exclude_uids: Optional[Iterable[str]] = None,
    ):
        self.workflow_ctrl.set_dataset_filter(exclude_datasets, exclude_names, exclude_uids)

    def reset_dataset_filter(self):
        self.workflow_ctrl.reset_dataset_filter()

    def filter_recordings_in_memory(self, recordings: Sequence[Recording]) -> List[Recording]:
        return self.workflow_ctrl.filter_recordings_in_memory(recordings)

    def _update_filter_summary(self):
        self.workflow_ctrl._update_filter_summary()

    def show_dataset_details(self, focus_matched: bool = False):
        self.workflow_ctrl.show_dataset_details(focus_matched=focus_matched)

    def open_dataset_filter(self):
        self.workflow_ctrl.open_dataset_filter()

    def _refresh_start_options(self):
        self.workflow_ctrl._refresh_start_options()

    def _browse_start_ckpt(self):
        self.workflow_ctrl._browse_start_ckpt()

    def _on_start_ckpt_changed(self, *args):
        self.workflow_ctrl._on_start_ckpt_changed(*args)

    def start_training(self):
        self.workflow_ctrl.start_training()

    def stop_training(self):
        self.workflow_ctrl.stop_training()

    def _on_train_epoch(self, row: dict):
        self.workflow_ctrl._on_train_epoch(row)

    def _on_train_done(self, result):
        self.workflow_ctrl._on_train_done(result)

    def refresh_models(self, select: Optional[str] = None):
        self.workflow_ctrl.refresh_models(select=select)

    def browse_checkpoint(self):
        self.workflow_ctrl.browse_checkpoint()

    def _on_model_selected(self, *args):
        self.workflow_ctrl._on_model_selected(*args)

    def _reset_decoder_ui(self):
        self.workflow_ctrl._reset_decoder_ui()

    def _decoder_from_ui(self) -> DecoderConfig:
        return self.workflow_ctrl._decoder_from_ui()

    def get_predictor(self, path: str, device: Optional[str] = None):
        return self.workflow_ctrl.get_predictor(path, device=device)

    def predict_current(self):
        self.workflow_ctrl.predict_current()

    def _merge_predictions(self, new: List[AnnotationPoint], lo: float, hi: float) -> List[AnnotationPoint]:
        return self.workflow_ctrl._merge_predictions(new, lo, hi)

    def _on_predicted(self, dense: np.ndarray, label: str, voltage: np.ndarray, t0: float):
        self.workflow_ctrl._on_predicted(dense, label, voltage, t0)

    def predict_folder(self):
        self.workflow_ctrl.predict_folder()

    def cancel_prediction(self):
        self.workflow_ctrl.cancel_prediction()

    def filtered_recordings_for_eval(self, recordings: Sequence[Recording]) -> List[Recording]:
        return self.workflow_ctrl.filtered_recordings_for_eval(recordings)

    def open_evaluation(self):
        self.workflow_ctrl.open_evaluation()

    def evaluate_selected_dataset(self, model_path: str, recordings: Sequence[Recording], *, fs: Optional[float] = None):
        return self.workflow_ctrl.evaluate_selected_dataset(model_path, recordings, fs=fs)

    def open_feeding_variables(self):
        self.workflow_ctrl.open_feeding_variables()

    # ------------------------------------------------------------------ shutdown
    def closeEvent(self, ev):
        if not self._confirm_discard():
            ev.ignore()
            return
        important = [w for w in list(self.workers) if w.isRunning() and w.name in ("train", "predict", "batch")]
        if important:
            r = QMessageBox.question(self, "Work in progress", "Training or prediction is still running. Stop it and quit?")
            if r != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
        self._spec_timer.stop()
        if self._spec_power_dlg is not None:
            self._spec_power_dlg.shutdown()
            self._spec_power_dlg.close()
        self._scan_gen += 1
        self._load_gen += 1
        self._spec_gen += 1
        proxy = getattr(self, "_mouse_proxy", None)
        if proxy is not None:
            try:
                proxy_timer = getattr(proxy, "timer", None)
                if proxy_timer is not None:
                    proxy_timer.stop()
                proxy.disconnect()
            except Exception:
                pass
        for w in list(self.workers):
            for sig in (w.progress, w.message, w.epoch_done, w.batch_done, w.done, w.failed, w.cancelled):
                try:
                    sig.disconnect()
                except (TypeError, RuntimeError):
                    pass
            w.stop()
        for w in list(self.workers):
            if w.isRunning():
                w.wait(15000)
            try:
                w.finished.disconnect(self._on_worker_finished)
            except (TypeError, RuntimeError):
                pass
            self.workers.discard(w)
            if self._scan_worker is w:
                self._scan_worker = None
            if self._load_worker is w:
                self._load_worker = None
            if self._spec_worker is w:
                self._spec_worker = None
            w.deleteLater()
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("window_state", self.saveState())
        super().closeEvent(ev)


def main():
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("NalamLab")
    app_icon = load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)
    saved_theme = str(QSettings("NalamLab", "EPGStudio").value("theme", "dark") or "dark")
    theme.apply_theme(app, saved_theme)
    win = EPGStudio()
    win.show()
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        win.open_recording(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
