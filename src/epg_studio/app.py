import sys
import os
import json
from typing import Optional, List, Dict, Tuple, Any

import numpy as np
from scipy import signal as sp_signal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem, QDockWidget,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
    QMessageBox, QHeaderView, QTabWidget, QTextEdit, QSplitter, QInputDialog,
    QLineEdit, QProgressBar, QCheckBox, QScrollArea, QScrollBar, QGraphicsItem,
    QGraphicsView, QGraphicsScene, QSizePolicy, QStylePainter, QStyleOptionButton,
    QStyle
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QRectF, QEvent, QObject, QSize, QTimer
from PyQt6.QtGui import (
    QColor, QAction, QActionGroup, QKeySequence, QPainter, QPen, QBrush,
    QFont, QFontMetrics, QFontMetricsF, QPainterPath, QGuiApplication, QPalette
)
import pyqtgraph as pg

from .epg_io import EPGFileHandler, AnnotationPoint, WAVEFORM_SPECS, END_CODES
from .models import build_model, load_trained_checkpoint, run_sliding_inference
from .trainer import (
    discover_paired_recordings, TrainingWorkerThread, ARCHITECTURE_DESCRIPTIONS
)
from .evaluation import EvaluationSuiteDialog


class ScalablePushButton(QPushButton):
    """
    A QPushButton that maintains a stable natural sizeHint (preventing layout
    compression loops) while dynamically scaling its rendered font size inside
    paintEvent so button text scales cleanly across all screen resolutions and
    never crops.
    """
    def __init__(
        self,
        text: str = "",
        parent: Optional[QWidget] = None,
        bg_color: Optional[str] = None,
        fg_color: Optional[str] = None,
        bold: bool = False,
        min_pt: float = 5.0,
        max_pt: float = 10.0,
        tooltip: str = ""
    ):
        super().__init__(text, parent)
        self._bold = bold
        self._min_pt = min_pt
        self._max_pt = max_pt
        self._bg_color = QColor(bg_color) if bg_color else None
        self._fg_color = QColor(fg_color) if fg_color else None

        self._base_font = QFont("Segoe UI", 9)
        self._base_font.setBold(bold)
        self._render_font = QFont(self._base_font)
        self._cached_state: Tuple[int, int, str] = (-1, -1, "")

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(26)
        if tooltip:
            self.setToolTip(tooltip)

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self._base_font)
        w = fm.horizontalAdvance(self.text()) + 20
        h = max(27, fm.height() + 10)
        return QSize(w, h)

    def minimumSizeHint(self) -> QSize:
        return QSize(36, 24)

    def _update_render_font(self, w: int, h: int, txt: str):
        if not txt or w <= 8 or h <= 8:
            return

        avail_w = max(6.0, float(w - 10))
        avail_h = max(6.0, float(h - 4))

        f = QFont(self._base_font)
        f.setBold(self._bold)

        target_pt = self._min_pt
        pt = min(self._max_pt, avail_h * 0.56)
        while pt >= self._min_pt:
            f.setPointSizeF(pt)
            fm = QFontMetricsF(f)
            if fm.horizontalAdvance(txt) <= avail_w and fm.height() <= avail_h:
                target_pt = pt
                break
            pt -= 0.25

        f.setPointSizeF(target_pt)
        self._render_font = f

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        txt = self.text()
        state_key = (w, h, txt)
        if state_key != self._cached_state:
            self._cached_state = state_key
            self._update_render_font(w, h, txt)

        painter = QStylePainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)

        # Draw native button bevel/frame without unscaled default text
        opt.text = ""
        if self._bg_color is not None:
            pal = QPalette(opt.palette)
            bg = self._bg_color if self.isEnabled() else self._bg_color.darker(150)
            pal.setColor(QPalette.ColorRole.Button, bg)
            opt.palette = pal

        painter.drawControl(QStyle.ControlElement.CE_PushButtonBevel, opt)

        # Draw scaled text centered inside the button rect
        painter.setFont(self._render_font)
        if self._fg_color is not None and self.isEnabled():
            text_color = self._fg_color
        else:
            group = QPalette.ColorGroup.Normal if self.isEnabled() else QPalette.ColorGroup.Disabled
            text_color = opt.palette.color(group, QPalette.ColorRole.ButtonText)

        painter.setPen(QPen(text_color))
        text_rect = self.rect().adjusted(4, 2, -4, -2)
        if self.isDown() or self.isChecked():
            text_rect.translate(1, 1)

        fm = QFontMetrics(self._render_font)
        draw_str = (
            fm.elidedText(txt, Qt.TextElideMode.ElideRight, max(10, text_rect.width()))
            if fm.horizontalAdvance(txt) > text_rect.width() + 2
            else txt
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine,
            draw_str
        )


class ElidedLabel(QLabel):
    """
    A QLabel that elides long text cleanly without expanding its sizeHint and
    crushing adjacent buttons in horizontal toolbars.
    """
    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def minimumSizeHint(self) -> QSize:
        return QSize(40, 20)

    def sizeHint(self) -> QSize:
        return QSize(120, 22)

    def paintEvent(self, event):
        painter = QPainter(self)
        fm = QFontMetrics(self.font())
        elided = fm.elidedText(self.text(), Qt.TextElideMode.ElideRight, max(10, self.width() - 4))
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


class DraggableAnnotationFlag(pg.GraphicsObject):
    """
    A small square waveform flag ('NP', 'C', 'pd', etc.) rendered flush to the LEFT
    of an annotation marker line. Uses ItemIgnoresTransformations so Qt's C++ scene
    graph maintains fixed pixel dimensions during window resizes and plot zooms.
    """
    def __init__(
        self,
        pt: AnnotationPoint,
        marker_line: pg.InfiniteLine,
        suite: "EPGAnnotationSuite",
        is_predicted: bool = False
    ):
        super().__init__()
        self.pt = pt
        self.marker_line = marker_line
        self.suite = suite
        self.is_predicted = is_predicted

        lookup_code = 8 if pt.code == 3 else (12 if pt.code in END_CODES else pt.code)
        spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(pt.code), "color": "#FFFFFF"})
        self.label_text = f"P:{spec['name']}" if is_predicted else spec["name"]
        self.color_hex = spec["color"]

        self.is_hovered = False
        self.is_dragging = False
        self._drag_start_time = pt.time_sec
        self._drag_start_view_x = pt.time_sec

        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(not is_predicted)
        if not is_predicted:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setZValue(55 if is_predicted else 65)

        self.font = QFont("Segoe UI", 8 if is_predicted else 9, QFont.Weight.Bold)
        w = 38.0 if is_predicted else 32.0
        self.flag_rect = QRectF(-w, -11.0, w, 22.0)

    def _sync_pixel_scale(self):
        pass

    def boundingRect(self) -> QRectF:
        return self.flag_rect.adjusted(-2.0, -2.0, 2.0, 2.0)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.flag_rect)
        return path

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        bg_color = QColor(self.color_hex)
        if self.is_predicted:
            bg_color.setAlpha(210)
        elif self.is_hovered or self.is_dragging:
            bg_color = bg_color.lighter(125)

        border_color = (
            QColor("#00E5FF") if self.is_predicted
            else (QColor("#FFFFFF") if (self.is_hovered or self.is_dragging) else QColor("#111111"))
        )
        painter.setBrush(QBrush(bg_color))
        painter.setPen(QPen(border_color, 1.5))
        painter.drawRoundedRect(self.flag_rect, 4.0, 4.0)

        painter.setFont(self.font)
        painter.setPen(QPen(QColor("#000000")))
        painter.drawText(self.flag_rect, Qt.AlignmentFlag.AlignCenter, self.label_text)

    def hoverEnterEvent(self, ev):
        if not self.is_predicted:
            self.is_hovered = True
            self.update()

    def hoverLeaveEvent(self, ev):
        if not self.is_predicted:
            self.is_hovered = False
            self.update()

    def mouseClickEvent(self, ev):
        if not self.is_predicted and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()

    def mouseDragEvent(self, ev):
        if self.is_predicted or ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return

        ev.accept()
        vb = self.suite.main_plot.plotItem.vb

        if ev.isStart():
            self.is_dragging = True
            self._drag_start_time = self.pt.time_sec
            start_scene = ev.buttonDownScenePos(Qt.MouseButton.LeftButton)
            self._drag_start_view_x = float(vb.mapSceneToView(start_scene).x())

        curr_view_x = float(vb.mapSceneToView(ev.scenePos()).x())
        delta_t = curr_view_x - self._drag_start_view_x
        new_t = self._drag_start_time + delta_t

        is_finish = ev.isFinish()
        if is_finish:
            self.is_dragging = False

        self.update()
        self.suite.on_annotation_marker_dragged(
            self.pt, self.marker_line, self, new_t, is_finish=is_finish
        )


class InferenceWorkerThread(QThread):
    finished_inference = pyqtSignal(list, str)
    failed_inference = pyqtSignal(str)

    def __init__(
        self,
        voltage: np.ndarray,
        fs: int = 100,
        time_offset_sec: float = 0.0,
        ckpt_path: Optional[str] = None,
        fallback_arch: str = "spectral_zoom_net",
        min_duration_sec: float = 2.0,
        persistence_scale: float = 1.0,
        use_viterbi_grammar: bool = True
    ):
        super().__init__()
        self.voltage = voltage
        self.fs = fs
        self.time_offset_sec = time_offset_sec
        self.ckpt_path = ckpt_path
        self.fallback_arch = fallback_arch
        self.min_duration_sec = min_duration_sec
        self.persistence_scale = persistence_scale
        self.use_viterbi_grammar = use_viterbi_grammar

    def run(self):
        try:
            if self.ckpt_path and os.path.isfile(self.ckpt_path):
                model, payload = load_trained_checkpoint(self.ckpt_path)
                cfg = payload.get("config", {})
                hp = payload.get("resolved_hparams", {})
                arch = hp.get("arch", payload.get("arch", cfg.get("architecture", self.fallback_arch)))
                win_samples = int(cfg.get("window_samples", 12000))
                best_ep = payload.get("best_epoch", payload.get("epoch", "?"))
                v_or = payload.get("val_overlap_rate_or", cfg.get("best_val_overlap_rate_or", 0.0))
                grammar_tag = f"+Viterbi(p={self.persistence_scale:.1f})" if self.use_viterbi_grammar else "+RawArgmax"
                model_label = (
                    f"{os.path.basename(os.path.dirname(self.ckpt_path))} "
                    f"[Ep {best_ep}, {arch}, ch={hp.get('base_ch')}, OR={float(v_or)*100:.1f}% {grammar_tag}]"
                )
            else:
                arch = self.fallback_arch
                model = build_model(arch, num_classes=7)
                win_samples = 12000
                model_label = f"Untrained {arch}"

            dense_preds = run_sliding_inference(
                model,
                self.voltage,
                arch=arch,
                fs=self.fs,
                window_samples=win_samples,
                use_viterbi_grammar=self.use_viterbi_grammar,
                persistence_scale=self.persistence_scale
            )
            points = EPGFileHandler.dense_labels_to_points(
                dense_preds,
                self.voltage,
                fs=self.fs,
                min_duration_sec=self.min_duration_sec,
                time_offset_sec=self.time_offset_sec
            )
            self.finished_inference.emit(points, model_label)
        except Exception as exc:
            self.failed_inference.emit(str(exc))


class EPGAnnotationSuite(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EPG-Studio")

        screen = QApplication.primaryScreen()
        if screen is not None:
            screen_geom = screen.availableGeometry()
            avail_w, avail_h = screen_geom.width(), screen_geom.height()
        else:
            avail_w, avail_h = 1440, 900

        target_width = max(860, int(avail_w * 0.88))
        target_height = max(560, int(avail_h * 0.86))
        self.resize(target_width, target_height)
        self.setMinimumSize(760, 500)

        self.fs: int = 100
        self.stitch_all_hours: bool = True
        self.time_offset_sec: float = 0.0
        self.annotation_cursor_mode: str = "static"

        # Y-Axis View State: [-y_half_span_mv + y_center_mv, +y_half_span_mv + y_center_mv]
        self.y_center_mv: float = 0.0
        self.y_half_span_mv: float = 5.0
        self.y_scroll_limit_mv: float = 50.0

        self.time_data = np.array([], dtype=np.float32)
        self.volt_data = np.array([], dtype=np.float32)

        # Dual Annotation Tracks: Manual (.ANA) and AI Predicted (.ANA)
        self.annotations: list[AnnotationPoint] = []
        self.predicted_annotations: list[AnnotationPoint] = []
        self.ana_view_mode: str = "compare"

        self.region_items: list[pg.LinearRegionItem] = []
        self.marker_lines: list[pg.InfiniteLine] = []
        self.flag_items: list[DraggableAnnotationFlag] = []
        self._pt_to_region_idx: dict[int, int] = {}

        self.cursor_time_sec: float = 0.0
        self.static_cursor_time_sec: float = 0.0

        self.current_file_path: str = ""
        self.hourly_files: list[str] = []
        self.current_hour_idx: int = 0
        self.current_hour_num: int = 1

        self.data_dir = os.path.join(os.getcwd(), "epgData")
        self.models_dir = os.path.join(os.getcwd(), "models")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)

        self.batch_steps_x: list[float] = []
        self.batch_loss_y: list[float] = []
        self.train_epochs_x: list[int] = []
        self.train_loss_y: list[float] = []
        self.val_loss_y: list[float] = []
        self.val_f1_y: list[float] = []
        self.train_worker: Optional[TrainingWorkerThread] = None

        pg.setConfigOptions(
            antialias=False,
            useOpenGL=False,
            segmentedLineMode="on"
        )

        self._build_ui()
        self._build_menu_and_shortcuts()
        self.refresh_dataset_summary()
        self.refresh_trained_models_list()
        self._on_architecture_selection_changed()

        QTimer.singleShot(0, self._set_initial_dock_proportions)

    def _set_initial_dock_proportions(self):
        if hasattr(self, "workflow_dock"):
            dock_w = max(310, min(500, int(self.width() * 0.33)))
            self.resizeDocks([self.workflow_dock], [dock_w], Qt.Orientation.Horizontal)

    def restore_workflow_dock(self):
        """Restores the Workflow dock panel to the right side of the main window if closed or floated."""
        if hasattr(self, "workflow_dock"):
            self.workflow_dock.setFloating(False)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.workflow_dock)
            self.workflow_dock.show()
            self.workflow_dock.raise_()
            self._set_initial_dock_proportions()

    def show_workflow_tab(self, tab_idx: int):
        """Ensures the Workflow dock is visible and switches to the requested tab."""
        if hasattr(self, "workflow_dock"):
            if not self.workflow_dock.isVisible():
                self.restore_workflow_dock()
            self.dock_tabs.setCurrentIndex(tab_idx)

    def reset_ui_layout(self):
        """Resets dock placement, vertical plot splitter proportions, and default Y-axis view bounds."""
        self.restore_workflow_dock()
        total_h = max(300, self.central_splitter.height())
        self.central_splitter.setSizes([
            int(total_h * 0.16),
            int(total_h * 0.56),
            int(total_h * 0.28)
        ])
        self.y_center_mv = 0.0
        self.y_half_span_mv = 5.0
        self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=True)

    @staticmethod
    def _configure_fast_plot(pw: pg.PlotWidget):
        """Optimizes QGraphicsView & QGraphicsScene flags for snappy resizing and panning."""
        pw.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        pw.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        pw.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState, True)
        pw.scene().setItemIndexMethod(QGraphicsScene.ItemIndexMethod.NoIndex)

    def _build_ui(self):
        main_container = QWidget()
        main_vlayout = QVBoxLayout(main_container)
        main_vlayout.setContentsMargins(6, 6, 6, 6)
        main_vlayout.setSpacing(4)
        self.setCentralWidget(main_container)

        # Toolbar Row 1: Recording File & Hourly Navigation
        toolbar_row1 = QHBoxLayout()
        toolbar_row1.setContentsMargins(0, 0, 0, 0)
        toolbar_row1.setSpacing(5)

        open_btn = ScalablePushButton(
            "Open Recording",
            bold=True,
            tooltip="Open raw EPG recording file from epgData/ (Shortcut: Ctrl+O)"
        )
        open_btn.clicked.connect(self.open_signal_dialog)
        toolbar_row1.addWidget(open_btn)

        self.prev_hour_btn = ScalablePushButton(
            "◀ Prev Hour",
            tooltip="Navigate to previous hourly recording block (Shortcut: Ctrl+Left)"
        )
        self.prev_hour_btn.setEnabled(False)
        self.prev_hour_btn.clicked.connect(self.load_prev_hour)
        toolbar_row1.addWidget(self.prev_hour_btn)

        self.hour_status_label = QLabel("Hour: --")
        self.hour_status_label.setStyleSheet("font-weight: bold; color: #81D4FA; padding: 0 4px;")
        self.hour_status_label.setToolTip("Current hourly file block in the recording sequence")
        toolbar_row1.addWidget(self.hour_status_label)

        self.next_hour_btn = ScalablePushButton(
            "Next Hour ▶",
            tooltip="Navigate to next hourly recording block (Shortcut: Ctrl+Right)"
        )
        self.next_hour_btn.setEnabled(False)
        self.next_hour_btn.clicked.connect(self.load_next_hour)
        toolbar_row1.addWidget(self.next_hour_btn)

        self.file_label = ElidedLabel("No file loaded")
        self.file_label.setStyleSheet("color: #B0BEC5; margin-left: 6px;")
        self.file_label.setToolTip("Currently loaded EPG recording file")
        toolbar_row1.addWidget(self.file_label, stretch=1)

        main_vlayout.addLayout(toolbar_row1)

        # Toolbar Row 2: Y-Axis Zoom Controls & Spectrogram Controls
        toolbar_row2 = QHBoxLayout()
        toolbar_row2.setContentsMargins(0, 0, 0, 0)
        toolbar_row2.setSpacing(5)

        y_span_lbl = QLabel("Y-Span (±mV):")
        y_span_lbl.setToolTip("Half-span vertical voltage range around Y-Center")
        toolbar_row2.addWidget(y_span_lbl)

        self.y_span_spin = QDoubleSpinBox()
        self.y_span_spin.setRange(0.05, 100.0)
        self.y_span_spin.setDecimals(2)
        self.y_span_spin.setSingleStep(0.5)
        self.y_span_spin.setValue(self.y_half_span_mv)
        self.y_span_spin.setToolTip("Set vertical view span [-Y to +Y mV] around Y-Center")
        self.y_span_spin.valueChanged.connect(self._on_y_span_spin_changed)
        toolbar_row2.addWidget(self.y_span_spin)

        self.y_zoom_in_btn = ScalablePushButton(
            "🔍+ Y Zoom In",
            bold=True,
            tooltip="Tighten vertical Y-axis span by 30%"
        )
        self.y_zoom_in_btn.clicked.connect(self.zoom_in_y_axis)
        toolbar_row2.addWidget(self.y_zoom_in_btn)

        self.y_zoom_out_btn = ScalablePushButton(
            "🔍- Y Zoom Out",
            bold=True,
            tooltip="Widen vertical Y-axis span by 40%"
        )
        self.y_zoom_out_btn.clicked.connect(self.zoom_out_y_axis)
        toolbar_row2.addWidget(self.y_zoom_out_btn)

        self.y_reset_btn = ScalablePushButton(
            "Center Y (0 mV)",
            tooltip="Re-center vertical Y-axis scroll to 0.0 mV"
        )
        self.y_reset_btn.clicked.connect(self.recenter_y_axis)
        toolbar_row2.addWidget(self.y_reset_btn)

        self.y_range_label = QLabel("[-5.00, +5.00] mV")
        self.y_range_label.setStyleSheet("color: #80CBC4; font-weight: bold; margin: 0 4px;")
        self.y_range_label.setToolTip("Active vertical voltage bounds")
        toolbar_row2.addWidget(self.y_range_label)

        toolbar_row2.addStretch(1)

        self.spec_mode_combo = QComboBox()
        self.spec_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.spec_mode_combo.setMinimumContentsLength(12)
        self.spec_mode_combo.setToolTip("Select time window source for spectrogram calculation")
        self.spec_mode_combo.addItem("Current View Window", "view")
        self.spec_mode_combo.addItem("Static Cursor (±15s)", "static")
        self.spec_mode_combo.addItem("Hover Cursor (±15s)", "hover")
        toolbar_row2.addWidget(self.spec_mode_combo)

        self.snap_spec_btn = ScalablePushButton(
            "Spectrogram",
            bg_color="#FFB300",
            fg_color="black",
            bold=True,
            tooltip="Compute 0–25 Hz spectrogram for the selected window (Shortcut: S)"
        )
        self.snap_spec_btn.clicked.connect(self.take_spectrogram_snapshot)
        toolbar_row2.addWidget(self.snap_spec_btn)

        main_vlayout.addLayout(toolbar_row2)

        # Freely Resizable Vertical Plot Splitter
        self.central_splitter = QSplitter(Qt.Orientation.Vertical)
        self.central_splitter.setChildrenCollapsible(False)
        self.central_splitter.setHandleWidth(6)
        self.central_splitter.setStyleSheet("""
            QSplitter::handle:vertical {
                background-color: #263238;
                border-top: 1px solid #37474F;
                border-bottom: 1px solid #37474F;
            }
            QSplitter::handle:vertical:hover {
                background-color: #00ACC1;
            }
        """)
        main_vlayout.addWidget(self.central_splitter, stretch=1)

        # 1. Top Overview Navigation Plot
        self.overview_widget = pg.PlotWidget(title="Recording Overview")
        self._configure_fast_plot(self.overview_widget)
        self.overview_widget.setMinimumHeight(45)
        self.overview_widget.setToolTip(
            "Full recording overview. Drag the blue region box or click anywhere on the trace to jump."
        )
        self.overview_widget.getAxis("bottom").enableAutoSIPrefix(False)
        self.overview_widget.getAxis("left").enableAutoSIPrefix(False)
        self.overview_widget.setLabel("bottom", "Time (s)")
        self.overview_widget.setLabel("left", "mV")
        self.overview_widget.setMouseEnabled(x=False, y=False)
        self.overview_widget.hideButtons()

        self.overview_curve = self.overview_widget.plot(pen=pg.mkPen("#90CAF9", width=1))
        self.overview_curve.setDownsampling(auto=True, method="peak")
        self.overview_curve.setClipToView(True)

        self.view_region = pg.LinearRegionItem([0, 60], brush=pg.mkBrush(66, 165, 245, 55))
        self.view_region.setZValue(10)
        self.overview_widget.addItem(self.view_region)
        self.view_region.sigRegionChanged.connect(self._sync_main_plot_from_overview)
        self.overview_widget.scene().sigMouseClicked.connect(self._on_overview_clicked)
        self.central_splitter.addWidget(self.overview_widget)

        # 2. Main Signal Trace Plot + Vertical Y-Axis ScrollBar Container
        main_plot_container = QWidget()
        main_plot_container.setMinimumHeight(80)
        main_plot_hlayout = QHBoxLayout(main_plot_container)
        main_plot_hlayout.setContentsMargins(0, 0, 0, 0)
        main_plot_hlayout.setSpacing(3)

        self.main_plot = pg.PlotWidget(title="EPG Signal Trace")
        self._configure_fast_plot(self.main_plot)
        self.main_plot.setToolTip(
            "Scroll Wheel: X-Zoom | Shift + Scroll Wheel: Y-Pan Up/Down | "
            "Left-Click: Place Static Cursor | Keys [1,2,4,5,6,7,8]: Insert Waveform Marker"
        )
        self.main_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.main_plot.getAxis("left").enableAutoSIPrefix(False)
        self.main_plot.setLabel("left", "Potential (mV)")
        self.main_plot.setLabel("bottom", "Time (s)")
        self.main_plot.showGrid(x=True, y=True, alpha=0.25)
        self.main_plot.setMouseEnabled(x=True, y=False)

        self.main_plot.viewport().installEventFilter(self)

        self.y_scrollbar = QScrollBar(Qt.Orientation.Vertical)
        self.y_scrollbar.setRange(-5000, 5000)
        self.y_scrollbar.setPageStep(500)
        self.y_scrollbar.setSingleStep(50)
        self.y_scrollbar.setValue(0)
        self.y_scrollbar.setToolTip("Scroll Y-Axis Up/Down (or hold Shift + Mouse Wheel over the trace)")
        self.y_scrollbar.valueChanged.connect(self._on_y_scrollbar_moved)

        main_plot_hlayout.addWidget(self.main_plot, stretch=1)
        main_plot_hlayout.addWidget(self.y_scrollbar)
        self.central_splitter.addWidget(main_plot_container)

        self.main_curve = self.main_plot.plot(pen=pg.mkPen("#FFFFFF", width=1))
        self.main_curve.setDownsampling(auto=True, method="peak")
        self.main_curve.setClipToView(True)

        self.vline = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("#FFEB3B", width=1, style=Qt.PenStyle.DashLine)
        )
        self.vline.setZValue(5)
        self.vline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.vline.setAcceptHoverEvents(False)
        self.main_plot.addItem(self.vline, ignoreBounds=True)

        self.static_vline = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#00E5FF", width=2, style=Qt.PenStyle.SolidLine),
            label="0.00 s",
            labelOpts={
                "position": 0.10,
                "color": (0, 229, 255),
                "fill": (15, 25, 35, 220),
                "border": pg.mkPen("#00E5FF", width=1)
            }
        )
        self.static_vline.setZValue(6)
        self.static_vline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.static_vline.setAcceptHoverEvents(False)
        self.static_vline.label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.static_vline.label.setAcceptHoverEvents(False)
        self.main_plot.addItem(self.static_vline, ignoreBounds=True)

        self._apply_y_bounds()

        self._mouse_move_proxy = pg.SignalProxy(
            self.main_plot.scene().sigMouseMoved, rateLimit=60, slot=self._on_mouse_moved_throttled
        )
        self.main_plot.scene().sigMouseClicked.connect(self._on_main_plot_clicked)
        self.main_plot.sigXRangeChanged.connect(self._sync_overview_from_main_plot)

        # 3. Bottom Spectrogram Snapshot Plot
        self.spec_plot = pg.PlotWidget(title="Spectrogram (0–25 Hz)")
        self._configure_fast_plot(self.spec_plot)
        self.spec_plot.setMinimumHeight(55)
        self.spec_plot.setToolTip("0–25 Hz power spectral density snapshot (Press S to update)")
        self.spec_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.spec_plot.getAxis("left").enableAutoSIPrefix(False)
        self.spec_plot.setLabel("left", "Frequency (Hz)")
        self.spec_plot.setLabel("bottom", "Time (s)")
        self.spec_plot.setMouseEnabled(x=True, y=False)
        self.spec_plot.setYRange(0, 25, padding=0)
        self.spec_img = pg.ImageItem()
        self.spec_plot.addItem(self.spec_img)
        cmap = pg.colormap.get("viridis")
        self.spec_img.setLookupTable(cmap.getLookupTable())
        self.central_splitter.addWidget(self.spec_plot)

        self.central_splitter.setStretchFactor(0, 2)
        self.central_splitter.setStretchFactor(1, 6)
        self.central_splitter.setStretchFactor(2, 3)
        self.central_splitter.setSizes([130, 500, 230])

        # 4. Right Workflow Dock
        self.workflow_dock = QDockWidget("Workflow Panel", self)
        self.workflow_dock.setMinimumWidth(260)
        self.workflow_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.dock_tabs = QTabWidget()
        self.workflow_dock.setWidget(self.dock_tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.workflow_dock)

        self._build_annotate_tab()
        self._build_train_tab()
        self._build_inference_tab()

    def _build_annotate_tab(self):
        ana_tab = QWidget()
        ana_layout = QVBoxLayout(ana_tab)
        ana_layout.setContentsMargins(6, 6, 6, 6)
        ana_layout.setSpacing(6)

        self.cursor_label = QLabel("Static: 0.00 s | Hover: 0.00 s")
        self.cursor_label.setStyleSheet("font-weight: bold; color: #4FC3F7;")
        self.cursor_label.setToolTip("Current static click cursor and hover cursor timestamps")
        self.cursor_label.setWordWrap(True)
        ana_layout.addWidget(self.cursor_label)

        view_mode_row = QHBoxLayout()
        view_mode_row.setSpacing(4)
        view_mode_row.addWidget(QLabel("Trace View:"))
        self.ana_view_combo = QComboBox()
        self.ana_view_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ana_view_combo.setMinimumContentsLength(10)
        self.ana_view_combo.setToolTip("Choose which annotation tracks are rendered on the signal trace")
        self.ana_view_combo.addItem("Compare Both", "compare")
        self.ana_view_combo.addItem("Manual .ANA Only", "manual")
        self.ana_view_combo.addItem("Predicted .ANA Only", "predicted")
        self.ana_view_combo.currentIndexChanged.connect(self._on_ana_view_mode_changed)
        view_mode_row.addWidget(self.ana_view_combo, stretch=1)

        self.show_pred_col_chk = QCheckBox("Pred Columns")
        self.show_pred_col_chk.setToolTip("Show or hide side-by-side Predicted .ANA comparison columns in the table")
        self.show_pred_col_chk.setChecked(True)
        self.show_pred_col_chk.toggled.connect(self.refresh_annotation_overlays)
        view_mode_row.addWidget(self.show_pred_col_chk)
        ana_layout.addLayout(view_mode_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(3)
        for code, spec in WAVEFORM_SPECS.items():
            if code in END_CODES:
                continue
            btn = ScalablePushButton(
                f"[{spec['key']}] {spec['name']}",
                bg_color=spec["color"],
                fg_color="black",
                bold=True,
                tooltip=f"Insert {spec['name']} waveform marker at active cursor (Shortcut: {spec['key']})"
            )
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            btn.clicked.connect(lambda checked, c=code: self.add_annotation_at_active_cursor(c))
            btn_row.addWidget(btn)
        ana_layout.addLayout(btn_row)

        self.ana_table = QTableWidget(0, 6)
        self.ana_table.setWordWrap(False)
        headers = ["Code", "Manual", "Start (s)", "Dur (s)", "Predicted", "Pred Δt"]
        self.ana_table.setHorizontalHeaderLabels(headers)
        header_tooltips = [
            "Stylet+ numeric waveform code",
            "Manual .ANA waveform label",
            "Transition start timestamp in seconds (click cell to jump view to timestamp)",
            "Bout duration in seconds",
            "AI predicted waveform state at this transition timestamp",
            "Time distance to the nearest predicted transition boundary"
        ]
        for col_idx, h_tip in enumerate(header_tooltips):
            h_item = self.ana_table.horizontalHeaderItem(col_idx)
            if h_item is not None:
                h_item.setToolTip(h_tip)

        self.ana_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ana_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.ana_table.verticalHeader().setDefaultSectionSize(23)
        self.ana_table.cellClicked.connect(self._on_ana_table_cell_clicked)
        self.ana_table.cellDoubleClicked.connect(self._jump_to_annotation_row)
        ana_layout.addWidget(self.ana_table, stretch=1)

        # 2x2 Grid for Annotation Management
        manage_grid = QGridLayout()
        manage_grid.setSpacing(4)

        del_btn = ScalablePushButton(
            "Delete Row",
            tooltip="Delete the currently selected annotation row from the active track"
        )
        del_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        del_btn.clicked.connect(self.delete_selected_annotation)
        manage_grid.addWidget(del_btn, 0, 0)

        accept_pred_btn = ScalablePushButton(
            "Accept Pred → Manual",
            bg_color="#66BB6A",
            fg_color="black",
            bold=True,
            tooltip="Copy all predicted markers into the editable Manual .ANA track"
        )
        accept_pred_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        accept_pred_btn.clicked.connect(self.accept_predictions_to_manual)
        manage_grid.addWidget(accept_pred_btn, 0, 1)

        clear_man_btn = ScalablePushButton(
            "Clear Manual .ANA",
            tooltip="Reset Manual .ANA annotations on the current recording"
        )
        clear_man_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        clear_man_btn.clicked.connect(self.clear_manual_annotations)
        manage_grid.addWidget(clear_man_btn, 1, 0)

        clear_pred_btn = ScalablePushButton(
            "Clear Pred .ANA",
            tooltip="Clear Predicted .ANA annotations from the current view"
        )
        clear_pred_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        clear_pred_btn.clicked.connect(self.clear_predicted_annotations)
        manage_grid.addWidget(clear_pred_btn, 1, 1)

        ana_layout.addLayout(manage_grid)

        # 2-Row Grid for .ANA File I/O
        io_grid = QGridLayout()
        io_grid.setSpacing(4)

        load_ana_btn = ScalablePushButton(
            "Load Manual .ANA",
            tooltip="Load a ground-truth or manual Stylet+ .ANA file"
        )
        load_ana_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        load_ana_btn.clicked.connect(self.load_ana_dialog)
        io_grid.addWidget(load_ana_btn, 0, 0)

        load_pred_btn = ScalablePushButton(
            "Load Pred .ANA",
            tooltip="Load a predicted .ANA file into the comparison track"
        )
        load_pred_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        load_pred_btn.clicked.connect(self.load_predicted_ana_dialog)
        io_grid.addWidget(load_pred_btn, 0, 1)

        save_ana_btn = ScalablePushButton(
            "Save Manual .ANA",
            bold=True,
            tooltip="Save Manual .ANA annotations to disk (Shortcut: Ctrl+S)"
        )
        save_ana_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        save_ana_btn.clicked.connect(self.save_ana_dialog)
        io_grid.addWidget(save_ana_btn, 1, 0, 1, 2)

        ana_layout.addLayout(io_grid)

        self.dock_tabs.addTab(ana_tab, "Annotate")

    def _build_train_tab(self):
        train_scroll = QScrollArea()
        train_scroll.setWidgetResizable(True)
        train_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        train_tab = QWidget()
        layout = QVBoxLayout(train_tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Group 1: Directories, Run Name & Checkpoint Retraining
        dir_group = QGroupBox("Dataset & Checkpoints")
        dir_form = QFormLayout(dir_group)
        dir_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        data_row = QHBoxLayout()
        self.train_data_edit = QLineEdit(self.data_dir)
        data_browse_btn = ScalablePushButton("Browse...", tooltip="Select folder containing paired EPG and .ANA files")
        data_browse_btn.clicked.connect(self.browse_training_data_dir)
        data_row.addWidget(self.train_data_edit, stretch=1)
        data_row.addWidget(data_browse_btn)
        dir_form.addRow("Data Folder:", data_row)

        self.dataset_summary_lbl = QLabel("Scanning epgData/...")
        self.dataset_summary_lbl.setStyleSheet("color: #81C784; font-weight: bold;")
        self.dataset_summary_lbl.setWordWrap(True)
        dir_form.addRow("Discovered:", self.dataset_summary_lbl)

        models_row = QHBoxLayout()
        self.models_dir_edit = QLineEdit(self.models_dir)
        models_browse_btn = ScalablePushButton("Browse...", tooltip="Select output directory for trained model runs")
        models_browse_btn.clicked.connect(self.browse_models_output_dir)
        models_row.addWidget(self.models_dir_edit, stretch=1)
        models_row.addWidget(models_browse_btn)
        dir_form.addRow("Models Dir:", models_row)

        self.model_name_edit = QLineEdit("r_padi_spectral_v1")
        dir_form.addRow("Run Name:", self.model_name_edit)

        self.exp_notes_edit = QLineEdit("")
        self.exp_notes_edit.setPlaceholderText("Optional experiment notes...")
        dir_form.addRow("Run Notes:", self.exp_notes_edit)

        self.resume_chk = QCheckBox("Retrain / Fine-Tune from Checkpoint")
        self.resume_chk.setToolTip(
            "Initialize weights from an existing checkpoint and lock structural architecture hyperparameters"
        )
        self.resume_chk.setStyleSheet("font-weight: bold; color: #FFD54F;")
        self.resume_chk.toggled.connect(self._on_resume_checkpoint_toggled)
        dir_form.addRow(self.resume_chk)

        resume_row = QHBoxLayout()
        self.resume_ckpt_combo = QComboBox()
        self.resume_ckpt_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.resume_ckpt_combo.setMinimumContentsLength(10)
        self.resume_ckpt_combo.setEnabled(False)
        self.resume_ckpt_combo.currentIndexChanged.connect(self._on_resume_checkpoint_selected)
        self.resume_browse_btn = ScalablePushButton("Browse .pt...", tooltip="Select a PyTorch .pt checkpoint file")
        self.resume_browse_btn.setEnabled(False)
        self.resume_browse_btn.clicked.connect(self.browse_resume_checkpoint_file)
        resume_row.addWidget(self.resume_ckpt_combo, stretch=1)
        resume_row.addWidget(self.resume_browse_btn)
        dir_form.addRow("Base Ckpt:", resume_row)

        layout.addWidget(dir_group)

        # Group 2: Model Architecture
        self.arch_group = QGroupBox("Model Architecture")
        arch_form = QFormLayout(self.arch_group)
        arch_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.train_arch_combo = QComboBox()
        self.train_arch_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.train_arch_combo.setMinimumContentsLength(12)
        self.train_arch_combo.addItem("MultiScaleSpectralEPGNet", "spectral_zoom_net")
        self.train_arch_combo.addItem("ContextEPGNet", "context_unet")
        self.train_arch_combo.addItem("EPGUNet1D", "unet1d")
        self.train_arch_combo.addItem("DiscoCNN1D", "disco_cnn")
        self.train_arch_combo.currentIndexChanged.connect(self._on_architecture_selection_changed)
        arch_form.addRow("Architecture:", self.train_arch_combo)

        self.arch_desc_lbl = QLabel("")
        self.arch_desc_lbl.setWordWrap(True)
        self.arch_desc_lbl.setStyleSheet(
            "background-color: #1E293B; color: #81D4FA; padding: 6px; border-radius: 4px;"
        )
        arch_form.addRow(self.arch_desc_lbl)

        ch_drop_row = QHBoxLayout()
        self.base_ch_combo = QComboBox()
        for ch_val in [16, 32, 48, 64]:
            self.base_ch_combo.addItem(f"{ch_val} ch", ch_val)
        self.base_ch_combo.setCurrentIndex(1)

        self.dropout_spin = QDoubleSpinBox()
        self.dropout_spin.setRange(0.0, 0.6)
        self.dropout_spin.setSingleStep(0.05)
        self.dropout_spin.setDecimals(2)
        self.dropout_spin.setValue(0.20)

        ch_drop_row.addWidget(QLabel("Channels:"))
        ch_drop_row.addWidget(self.base_ch_combo, stretch=1)
        ch_drop_row.addWidget(QLabel("Dropout:"))
        ch_drop_row.addWidget(self.dropout_spin, stretch=1)
        arch_form.addRow("Capacity:", ch_drop_row)

        self.spectral_params_widget = QWidget()
        spec_row = QHBoxLayout(self.spectral_params_widget)
        spec_row.setContentsMargins(0, 0, 0, 0)
        self.tcn_blocks_spin = QSpinBox()
        self.tcn_blocks_spin.setRange(1, 8)
        self.tcn_blocks_spin.setValue(4)
        self.tcn_blocks_spin.setToolTip("Number of dilated Meso-scale (1.0s) TCN residual blocks")
        self.macro_dim_combo = QComboBox()
        for m_val in [32, 64, 96, 128]:
            self.macro_dim_combo.addItem(f"{m_val} dim", m_val)
        self.macro_dim_combo.setCurrentIndex(1)
        self.macro_dim_combo.setToolTip("Hidden dimension of the Macro-scale (5.0s) bidirectional GRU context stream")
        spec_row.addWidget(QLabel("TCN Blocks:"))
        spec_row.addWidget(self.tcn_blocks_spin, stretch=1)
        spec_row.addWidget(QLabel("Macro Dim:"))
        spec_row.addWidget(self.macro_dim_combo, stretch=1)
        self.spectral_params_lbl = QLabel("Spectral Zoom:")
        arch_form.addRow(self.spectral_params_lbl, self.spectral_params_widget)

        self.transformer_params_widget = QWidget()
        tf_row = QHBoxLayout(self.transformer_params_widget)
        tf_row.setContentsMargins(0, 0, 0, 0)
        self.tf_layers_spin = QSpinBox()
        self.tf_layers_spin.setRange(1, 8)
        self.tf_layers_spin.setValue(2)
        self.tf_heads_combo = QComboBox()
        for h_val in [2, 4, 8]:
            self.tf_heads_combo.addItem(f"{h_val} heads", h_val)
        self.tf_heads_combo.setCurrentIndex(1)
        tf_row.addWidget(QLabel("Layers:"))
        tf_row.addWidget(self.tf_layers_spin, stretch=1)
        tf_row.addWidget(QLabel("Heads:"))
        tf_row.addWidget(self.tf_heads_combo, stretch=1)
        self.transformer_params_lbl = QLabel("Transformer:")
        arch_form.addRow(self.transformer_params_lbl, self.transformer_params_widget)

        layout.addWidget(self.arch_group)

        # Group 3: Training Hyperparameters
        hp_group = QGroupBox("Training Hyperparameters")
        hp_form = QFormLayout(hp_group)
        hp_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        win_stride_row = QHBoxLayout()
        self.win_spin = QSpinBox()
        self.win_spin.setRange(1024, 60000)
        self.win_spin.setSingleStep(1000)
        self.win_spin.setValue(12000)
        self.win_spin.setToolTip("Sliding window length in samples (12000 = 120s @ 100Hz)")
        self.stride_spin = QSpinBox()
        self.stride_spin.setRange(512, 60000)
        self.stride_spin.setSingleStep(1000)
        self.stride_spin.setValue(6000)
        self.stride_spin.setToolTip("Sliding window stride in samples")
        win_stride_row.addWidget(QLabel("Win:"))
        win_stride_row.addWidget(self.win_spin, stretch=1)
        win_stride_row.addWidget(QLabel("Stride:"))
        win_stride_row.addWidget(self.stride_spin, stretch=1)
        hp_form.addRow("Windowing:", win_stride_row)

        self.split_mode_combo = QComboBox()
        self.split_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.split_mode_combo.setMinimumContentsLength(12)
        self.split_mode_combo.addItem("Contiguous Block Split per Recording", "contiguous_block")
        self.split_mode_combo.addItem("Whole Recording Split", "recording_level")
        hp_form.addRow("Split Mode:", self.split_mode_combo)

        split_seed_row = QHBoxLayout()
        self.val_split_spin = QDoubleSpinBox()
        self.val_split_spin.setRange(0.05, 0.50)
        self.val_split_spin.setSingleStep(0.05)
        self.val_split_spin.setDecimals(2)
        self.val_split_spin.setValue(0.20)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(42)
        split_seed_row.addWidget(QLabel("Val Split:"))
        split_seed_row.addWidget(self.val_split_spin, stretch=1)
        split_seed_row.addWidget(QLabel("Seed:"))
        split_seed_row.addWidget(self.seed_spin, stretch=1)
        hp_form.addRow("Validation:", split_seed_row)

        self.ckpt_metric_combo = QComboBox()
        self.ckpt_metric_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ckpt_metric_combo.setMinimumContentsLength(12)
        self.ckpt_metric_combo.setToolTip("Metric used to select best_model.pt")
        self.ckpt_metric_combo.addItem("Combined Segmentation Score", "combined_score")
        self.ckpt_metric_combo.addItem("Validation Loss", "val_loss")
        hp_form.addRow("Ckpt Metric:", self.ckpt_metric_combo)

        ep_pat_row = QHBoxLayout()
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(30)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(0, 100)
        self.patience_spin.setValue(8)
        ep_pat_row.addWidget(QLabel("Epochs:"))
        ep_pat_row.addWidget(self.epochs_spin, stretch=1)
        ep_pat_row.addWidget(QLabel("Patience:"))
        ep_pat_row.addWidget(self.patience_spin, stretch=1)
        hp_form.addRow("Schedule:", ep_pat_row)

        opt_row = QHBoxLayout()
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(12)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(5)
        self.lr_spin.setRange(0.00001, 0.1)
        self.lr_spin.setSingleStep(0.0001)
        self.lr_spin.setValue(0.0003)
        self.wd_spin = QDoubleSpinBox()
        self.wd_spin.setDecimals(6)
        self.wd_spin.setRange(0.0, 0.1)
        self.wd_spin.setSingleStep(0.0001)
        self.wd_spin.setValue(0.0001)
        opt_row.addWidget(QLabel("Batch:"))
        opt_row.addWidget(self.batch_spin, stretch=1)
        opt_row.addWidget(QLabel("LR:"))
        opt_row.addWidget(self.lr_spin, stretch=1)
        opt_row.addWidget(QLabel("WD:"))
        opt_row.addWidget(self.wd_spin, stretch=1)
        hp_form.addRow("AdamW:", opt_row)

        sched_cw_row = QHBoxLayout()
        self.sched_combo = QComboBox()
        self.sched_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sched_combo.setMinimumContentsLength(10)
        self.sched_combo.addItem("Warmup + CosineAnnealingLR", "cosine")
        self.sched_combo.addItem("Warmup + ReduceLROnPlateau", "plateau")
        self.sched_combo.addItem("Warmup + StepLR", "step")
        self.sched_combo.addItem("Constant LR", "none")

        self.cw_power_spin = QDoubleSpinBox()
        self.cw_power_spin.setRange(0.0, 1.0)
        self.cw_power_spin.setSingleStep(0.05)
        self.cw_power_spin.setDecimals(2)
        self.cw_power_spin.setValue(0.25)

        sched_cw_row.addWidget(self.sched_combo, stretch=1)
        sched_cw_row.addWidget(QLabel("Wt Pow:"))
        sched_cw_row.addWidget(self.cw_power_spin)
        hp_form.addRow("LR & Balance:", sched_cw_row)

        gram_row = QHBoxLayout()
        self.grammar_loss_chk = QCheckBox("Syntax Grammar Loss")
        self.grammar_loss_chk.setToolTip("Apply transition syntax regularization loss (C→pd→C, E1→E2)")
        self.grammar_loss_chk.setChecked(True)
        self.grammar_weight_spin = QDoubleSpinBox()
        self.grammar_weight_spin.setRange(0.0, 5.0)
        self.grammar_weight_spin.setSingleStep(0.05)
        self.grammar_weight_spin.setValue(0.25)
        gram_row.addWidget(self.grammar_loss_chk, stretch=1)
        gram_row.addWidget(QLabel("Wt:"))
        gram_row.addWidget(self.grammar_weight_spin)
        hp_form.addRow("Regularization:", gram_row)

        self.auto_eval_chk = QCheckBox("Auto-Open Evaluation Suite on Completion")
        self.auto_eval_chk.setChecked(True)
        hp_form.addRow(self.auto_eval_chk)

        layout.addWidget(hp_group)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(5)
        self.start_train_btn = ScalablePushButton(
            "▶ Start Training",
            bg_color="#4CAF50",
            fg_color="black",
            bold=True,
            tooltip="Start PyTorch training session"
        )
        self.start_train_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.start_train_btn.clicked.connect(self.start_training_session)
        ctrl_row.addWidget(self.start_train_btn, stretch=2)

        self.stop_train_btn = ScalablePushButton(
            "■ Stop Early",
            bg_color="#EF5350",
            fg_color="black",
            bold=True,
            tooltip="Stop training after the current batch and save checkpoint"
        )
        self.stop_train_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.stop_train_btn.setEnabled(False)
        self.stop_train_btn.clicked.connect(self.stop_training_session)
        ctrl_row.addWidget(self.stop_train_btn, stretch=1)

        eval_btn = ScalablePushButton(
            "Evaluation Suite",
            bg_color="#AB47BC",
            fg_color="white",
            bold=True,
            tooltip="Open Model Evaluation & DiscoEPG Overlap Suite (Shortcut: Ctrl+E)"
        )
        eval_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        eval_btn.clicked.connect(lambda: self.open_evaluation_suite_dialog())
        ctrl_row.addWidget(eval_btn, stretch=1)
        layout.addLayout(ctrl_row)

        self.train_progress = QProgressBar()
        self.train_progress.setValue(0)
        layout.addWidget(self.train_progress)

        self.train_status_lbl = QLabel("Ready to train.")
        self.train_status_lbl.setStyleSheet("color: #B0BEC5;")
        self.train_status_lbl.setWordWrap(True)
        layout.addWidget(self.train_status_lbl)

        self.loss_plot = pg.PlotWidget(title="Training Monitor")
        self._configure_fast_plot(self.loss_plot)
        self.loss_plot.setMinimumHeight(175)
        self.loss_plot.setToolTip("Live batch/epoch loss and validation Macro F1 curves (★ marks best checkpoint)")
        self.loss_plot.setLabel("bottom", "Epoch")
        self.loss_plot.setLabel("left", "Loss / F1 Score")
        self.loss_plot.showGrid(x=True, y=True, alpha=0.3)
        self.loss_plot.addLegend(offset=(10, 10))

        self.batch_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen(QColor(41, 182, 246, 130), width=1), name="Live Batch Loss"
        )
        self.train_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#29B6F6", width=2), symbol="o", symbolSize=6, symbolBrush="#29B6F6", name="Train Loss"
        )
        self.val_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#FFA726", width=2), symbol="s", symbolSize=6, symbolBrush="#FFA726", name="Val Loss"
        )
        self.val_f1_curve = self.loss_plot.plot(
            pen=pg.mkPen("#66BB6A", width=2, style=Qt.PenStyle.DashLine),
            symbol="t", symbolSize=6, symbolBrush="#66BB6A", name="Val Macro F1"
        )
        self.best_ckpt_marker = self.loss_plot.plot(
            pen=None, symbol="star", symbolSize=14, symbolBrush="#FFEB3B", symbolPen="#000000", name="Best Checkpoint"
        )
        layout.addWidget(self.loss_plot)

        train_scroll.setWidget(train_tab)
        self.dock_tabs.addTab(train_scroll, "Train Model")

    def _build_inference_tab(self):
        inf_scroll = QScrollArea()
        inf_scroll.setWidgetResizable(True)
        inf_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        inf_tab = QWidget()
        layout = QVBoxLayout(inf_tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        sel_group = QGroupBox("Trained Checkpoint")
        sel_layout = QVBoxLayout(sel_group)

        combo_row = QHBoxLayout()
        self.trained_model_combo = QComboBox()
        self.trained_model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.trained_model_combo.setMinimumContentsLength(12)
        self.trained_model_combo.setToolTip("Select a trained model checkpoint from models/")
        self.trained_model_combo.currentIndexChanged.connect(self._on_selected_model_changed)
        combo_row.addWidget(self.trained_model_combo, stretch=1)

        refresh_btn = ScalablePushButton("↻ Refresh", tooltip="Rescan models/ directory for checkpoints")
        refresh_btn.clicked.connect(self.refresh_trained_models_list)
        combo_row.addWidget(refresh_btn)
        sel_layout.addLayout(combo_row)

        self.model_info_lbl = QLabel("No trained models found in models/ yet.")
        self.model_info_lbl.setWordWrap(True)
        self.model_info_lbl.setStyleSheet(
            "background-color: #1E293B; color: #81D4FA; padding: 6px; border-radius: 4px;"
        )
        sel_layout.addWidget(self.model_info_lbl)

        self.viterbi_grammar_chk = QCheckBox("Use Viterbi Grammar Decoder")
        self.viterbi_grammar_chk.setToolTip(
            "Apply Boundary-Guided Duration-Prior Viterbi Grammar Decoder (NP→C, C→pd→C, E1→E2)"
        )
        self.viterbi_grammar_chk.setChecked(True)
        self.viterbi_grammar_chk.setStyleSheet("font-weight: bold; color: #AED581;")
        sel_layout.addWidget(self.viterbi_grammar_chk)

        post_row = QHBoxLayout()
        post_row.addWidget(QLabel("Min Bout (s):"))
        self.min_bout_spin = QDoubleSpinBox()
        self.min_bout_spin.setRange(0.2, 30.0)
        self.min_bout_spin.setSingleStep(0.5)
        self.min_bout_spin.setValue(2.0)
        self.min_bout_spin.setToolTip(
            "Base minimum bout duration (s) for short waveforms; sustained states scale proportionally"
        )
        post_row.addWidget(self.min_bout_spin, stretch=1)

        post_row.addWidget(QLabel("Persistence:"))
        self.persistence_spin = QDoubleSpinBox()
        self.persistence_spin.setRange(0.2, 5.0)
        self.persistence_spin.setSingleStep(0.2)
        self.persistence_spin.setValue(1.0)
        self.persistence_spin.setToolTip(
            "Scales state self-persistence in Viterbi decoding (increase to 1.5–2.5 for fewer/longer bouts)"
        )
        post_row.addWidget(self.persistence_spin, stretch=1)
        sel_layout.addLayout(post_row)

        layout.addWidget(sel_group)

        run_curr_btn = ScalablePushButton(
            "▶ Run Inference on Signal",
            bg_color="#29B6F6",
            fg_color="black",
            bold=True,
            tooltip="Run AI inference on the currently loaded signal and populate the Predicted .ANA track"
        )
        run_curr_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        run_curr_btn.setMinimumHeight(30)
        run_curr_btn.clicked.connect(self.trigger_ai_inference_on_current)
        layout.addWidget(run_curr_btn)

        batch_btn = ScalablePushButton(
            "Batch Predict Folder...",
            bold=True,
            tooltip="Run batch inference on a folder of EPG files and save _pred.ANA files"
        )
        batch_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        batch_btn.setMinimumHeight(28)
        batch_btn.clicked.connect(self.run_batch_folder_inference)
        layout.addWidget(batch_btn)

        eval_suite_btn = ScalablePushButton(
            "Evaluation Suite",
            bg_color="#AB47BC",
            fg_color="white",
            bold=True,
            tooltip="Open Model Evaluation & DiscoEPG Overlap Suite (Shortcut: Ctrl+E)"
        )
        eval_suite_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        eval_suite_btn.setMinimumHeight(28)
        eval_suite_btn.clicked.connect(lambda: self.open_evaluation_suite_dialog())
        layout.addWidget(eval_suite_btn)

        self.ai_log = QTextEdit()
        self.ai_log.setReadOnly(True)
        self.ai_log.setPlaceholderText("Training, Evaluation & Inference logs...")
        layout.addWidget(self.ai_log, stretch=1)

        inf_scroll.setWidget(inf_tab)
        self.dock_tabs.addTab(inf_scroll, "Inference & Eval")

    def _build_menu_and_shortcuts(self):
        menubar = self.menuBar()

        # File Menu
        file_menu = menubar.addMenu("&File")
        open_act = QAction("Open Recording...", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self.open_signal_dialog)
        file_menu.addAction(open_act)

        prev_hr_act = QAction("Previous Hour Block (.D0x)", self)
        prev_hr_act.setShortcut(QKeySequence("Ctrl+Left"))
        prev_hr_act.triggered.connect(self.load_prev_hour)
        file_menu.addAction(prev_hr_act)

        next_hr_act = QAction("Next Hour Block (.D0x)", self)
        next_hr_act.setShortcut(QKeySequence("Ctrl+Right"))
        next_hr_act.triggered.connect(self.load_next_hour)
        file_menu.addAction(next_hr_act)

        file_menu.addSeparator()

        load_ana_act = QAction("Load Manual .ANA File...", self)
        load_ana_act.triggered.connect(self.load_ana_dialog)
        file_menu.addAction(load_ana_act)

        load_pred_act = QAction("Load Predicted .ANA File...", self)
        load_pred_act.triggered.connect(self.load_predicted_ana_dialog)
        file_menu.addAction(load_pred_act)

        clear_ana_act = QAction("Clear Manual .ANA From View", self)
        clear_ana_act.triggered.connect(self.clear_manual_annotations)
        file_menu.addAction(clear_ana_act)

        clear_pred_act = QAction("Clear Predicted .ANA From View", self)
        clear_pred_act.triggered.connect(self.clear_predicted_annotations)
        file_menu.addAction(clear_pred_act)

        save_act = QAction("Save Manual Annotations (.ANA)...", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self.save_ana_dialog)
        file_menu.addAction(save_act)

        # View Menu (Restores closed/floated Workflow Dock & resets layout)
        view_menu = menubar.addMenu("&View")

        toggle_dock_act = self.workflow_dock.toggleViewAction()
        toggle_dock_act.setText("Show Workflow Panel")
        view_menu.addAction(toggle_dock_act)

        restore_dock_act = QAction("Restore Workflow Panel to Side", self)
        restore_dock_act.triggered.connect(self.restore_workflow_dock)
        view_menu.addAction(restore_dock_act)

        view_menu.addSeparator()

        show_ana_tab_act = QAction("Show Annotate Tab", self)
        show_ana_tab_act.triggered.connect(lambda: self.show_workflow_tab(0))
        view_menu.addAction(show_ana_tab_act)

        show_train_tab_act = QAction("Show Train Model Tab", self)
        show_train_tab_act.triggered.connect(lambda: self.show_workflow_tab(1))
        view_menu.addAction(show_train_tab_act)

        show_inf_tab_act = QAction("Show Inference & Eval Tab", self)
        show_inf_tab_act.triggered.connect(lambda: self.show_workflow_tab(2))
        view_menu.addAction(show_inf_tab_act)

        view_menu.addSeparator()

        reset_layout_act = QAction("Reset Window & Plot Layout", self)
        reset_layout_act.triggered.connect(self.reset_ui_layout)
        view_menu.addAction(reset_layout_act)

        # Evaluate Menu
        eval_menu = menubar.addMenu("&Evaluate")
        open_eval_act = QAction("Open Evaluation Suite...", self)
        open_eval_act.setShortcut(QKeySequence("Ctrl+E"))
        open_eval_act.triggered.connect(lambda: self.open_evaluation_suite_dialog())
        eval_menu.addAction(open_eval_act)

        # Options Menu
        options_menu = menubar.addMenu("&Options")

        fs_act = QAction(f"Set Sampling Rate (Current: {self.fs} Hz)...", self)
        fs_act.triggered.connect(lambda: self.configure_sampling_rate(fs_act))
        options_menu.addAction(fs_act)

        y_span_act = QAction("Set Y-Axis View Span (±Y mV)...", self)
        y_span_act.triggered.connect(self.configure_y_span_dialog)
        options_menu.addAction(y_span_act)

        cursor_mode_menu = options_menu.addMenu("Annotation Position Cursor")
        cursor_group = QActionGroup(self)
        cursor_group.setExclusive(True)

        self.act_static_target = QAction("Static Click Cursor (Cyan)", self, checkable=True)
        self.act_static_target.setChecked(True)
        self.act_static_target.triggered.connect(lambda: self.set_annotation_cursor_mode("static"))
        cursor_group.addAction(self.act_static_target)
        cursor_mode_menu.addAction(self.act_static_target)

        self.act_hover_target = QAction("Dynamic Hover Cursor (Yellow)", self, checkable=True)
        self.act_hover_target.triggered.connect(lambda: self.set_annotation_cursor_mode("hover"))
        cursor_group.addAction(self.act_hover_target)
        cursor_mode_menu.addAction(self.act_hover_target)

        options_menu.addSeparator()

        self.stitch_act = QAction("Stitch All Hourly Files (.D01–.D08) Into Continuous Trace", self)
        self.stitch_act.setCheckable(True)
        self.stitch_act.setChecked(self.stitch_all_hours)
        self.stitch_act.triggered.connect(self.toggle_stitch_all_hours)
        options_menu.addAction(self.stitch_act)

        for code, spec in WAVEFORM_SPECS.items():
            shortcut_act = QAction(f"Annotate {spec['name']}", self)
            shortcut_act.setShortcut(QKeySequence(spec["key"]))
            shortcut_act.triggered.connect(lambda checked, c=code: self.add_annotation_at_active_cursor(c))
            self.addAction(shortcut_act)

        pd_alias_act = QAction("Annotate pd (Key 3 alias)", self)
        pd_alias_act.setShortcut(QKeySequence("3"))
        pd_alias_act.triggered.connect(lambda: self.add_annotation_at_active_cursor(8))
        self.addAction(pd_alias_act)

        spec_shortcut = QAction("Take Spectrogram Snapshot", self)
        spec_shortcut.setShortcut(QKeySequence("S"))
        spec_shortcut.triggered.connect(self.take_spectrogram_snapshot)
        self.addAction(spec_shortcut)

    # --- Per-Architecture Dynamic Hyperparameter Visibility & Checkpoint Locking ---

    def _on_architecture_selection_changed(self):
        arch = self.train_arch_combo.currentData()
        desc = ARCHITECTURE_DESCRIPTIONS.get(arch, "")
        self.arch_desc_lbl.setText(desc)

        is_spectral = (arch == "spectral_zoom_net")
        is_context_tf = (arch == "context_unet")
        is_disco = (arch == "disco_cnn")

        self.spectral_params_lbl.setVisible(is_spectral)
        self.spectral_params_widget.setVisible(is_spectral)

        self.transformer_params_lbl.setVisible(is_context_tf)
        self.transformer_params_widget.setVisible(is_context_tf)

        if is_disco:
            self.win_spin.setValue(1024)
            self.stride_spin.setValue(1024)
            self.win_spin.setEnabled(False)
            self.stride_spin.setEnabled(False)
        else:
            if not self.resume_chk.isChecked():
                self.win_spin.setEnabled(True)
                self.stride_spin.setEnabled(True)
            if self.win_spin.value() == 1024:
                self.win_spin.setValue(12000 if is_spectral else 4096)
                self.stride_spin.setValue(6000 if is_spectral else 2048)

    def _on_resume_checkpoint_toggled(self, checked: bool):
        self.resume_ckpt_combo.setEnabled(checked)
        self.resume_browse_btn.setEnabled(checked)

        structural_widgets = [
            self.train_arch_combo,
            self.base_ch_combo,
            self.tcn_blocks_spin,
            self.macro_dim_combo,
            self.tf_layers_spin,
            self.tf_heads_combo,
        ]
        for w in structural_widgets:
            w.setEnabled(not checked)

        if checked:
            self.arch_group.setTitle("Model Architecture (Locked)")
            self._on_resume_checkpoint_selected()
        else:
            self.arch_group.setTitle("Model Architecture")
            self._on_architecture_selection_changed()

    def browse_resume_checkpoint_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select PyTorch Checkpoint (.pt)", self.models_dir, "PyTorch Checkpoint (*.pt)"
        )
        if path:
            label = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"
            self.resume_ckpt_combo.addItem(label, path)
            self.resume_ckpt_combo.setCurrentIndex(self.resume_ckpt_combo.count() - 1)

    def _on_resume_checkpoint_selected(self):
        if not self.resume_chk.isChecked():
            return
        ckpt_path = self.resume_ckpt_combo.currentData()
        if not ckpt_path or not os.path.isfile(ckpt_path):
            return
        try:
            _, payload = load_trained_checkpoint(ckpt_path, device="cpu")
            hp = payload.get("resolved_hparams", {})
            cfg = payload.get("config", {})

            arch = hp.get("arch", cfg.get("architecture", "spectral_zoom_net"))
            for i in range(self.train_arch_combo.count()):
                if self.train_arch_combo.itemData(i) == arch:
                    self.train_arch_combo.setCurrentIndex(i)
                    break

            base_ch = int(hp.get("base_ch", cfg.get("base_channels", 32)))
            for i in range(self.base_ch_combo.count()):
                if self.base_ch_combo.itemData(i) == base_ch:
                    self.base_ch_combo.setCurrentIndex(i)
                    break

            self.tcn_blocks_spin.setValue(int(hp.get("tcn_blocks", cfg.get("tcn_blocks", 4))))
            macro_dim = int(hp.get("macro_dim", cfg.get("macro_dim", 64)))
            for i in range(self.macro_dim_combo.count()):
                if self.macro_dim_combo.itemData(i) == macro_dim:
                    self.macro_dim_combo.setCurrentIndex(i)
                    break

            self.tf_layers_spin.setValue(int(hp.get("num_layers", cfg.get("transformer_layers", 2))))
            nhead = int(hp.get("nhead", cfg.get("transformer_heads", 4)))
            for i in range(self.tf_heads_combo.count()):
                if self.tf_heads_combo.itemData(i) == nhead:
                    self.tf_heads_combo.setCurrentIndex(i)
                    break

            if "window_samples" in cfg:
                self.win_spin.setValue(int(cfg["window_samples"]))
            if "stride_samples" in cfg:
                self.stride_spin.setValue(int(cfg["stride_samples"]))
        except Exception as exc:
            QMessageBox.warning(self, "Checkpoint Read Warning", f"Could not inspect checkpoint:\n{exc}")

    # --- Total Y-Axis Span (-Y to +Y mV) + Shift+Wheel Y-Panning ---

    def configure_y_span_dialog(self):
        val, ok = QInputDialog.getDouble(
            self,
            "Set Y-Axis View Span (±Y mV)",
            "Enter half-span Y (mV) so view covers [-Y, +Y] around Y-Center:",
            value=self.y_half_span_mv,
            min=0.05,
            max=100.0,
            decimals=2
        )
        if ok:
            self.y_span_spin.setValue(val)

    def _on_y_span_spin_changed(self, val: float):
        self.y_half_span_mv = float(val)
        self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=False)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.main_plot.viewport() and event.type() == QEvent.Type.Wheel:
            modifiers = QApplication.keyboardModifiers()
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                delta_y = event.angleDelta().y()
                if delta_y == 0:
                    delta_y = event.angleDelta().x()
                if delta_y != 0:
                    step_mv = (delta_y / 120.0) * (self.y_half_span_mv * 0.22)
                    self.y_center_mv = float(
                        np.clip(self.y_center_mv + step_mv, -self.y_scroll_limit_mv, self.y_scroll_limit_mv)
                    )
                    self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=False)
                event.accept()
                return True
        return super().eventFilter(obj, event)

    def _on_y_scrollbar_moved(self, val: int):
        self.y_center_mv = -float(val) / 100.0
        self._apply_y_bounds(sync_scrollbar=False, sync_spinbox=False)

    def zoom_in_y_axis(self):
        self.y_half_span_mv = max(0.05, round(self.y_half_span_mv * 0.70, 2))
        self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=True)

    def zoom_out_y_axis(self):
        self.y_half_span_mv = min(100.0, round(self.y_half_span_mv * 1.40, 2))
        self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=True)

    def recenter_y_axis(self):
        self.y_center_mv = 0.0
        self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=True)

    def _get_manual_flag_y_pos(self) -> float:
        ymin = self.y_center_mv - self.y_half_span_mv
        ymax = self.y_center_mv + self.y_half_span_mv
        return ymax - 0.07 * (ymax - ymin)

    def _get_pred_flag_y_pos(self) -> float:
        ymin = self.y_center_mv - self.y_half_span_mv
        ymax = self.y_center_mv + self.y_half_span_mv
        return ymin + 0.09 * (ymax - ymin)

    def _apply_y_bounds(self, sync_scrollbar: bool = True, sync_spinbox: bool = True):
        ymin = self.y_center_mv - self.y_half_span_mv
        ymax = self.y_center_mv + self.y_half_span_mv
        self.main_plot.setYRange(ymin, ymax, padding=0.0)
        self.overview_widget.setYRange(ymin, ymax, padding=0.05)

        if hasattr(self, "y_range_label"):
            self.y_range_label.setText(f"[{ymin:+.2f}, {ymax:+.2f}] mV")

        if sync_spinbox and hasattr(self, "y_span_spin"):
            self.y_span_spin.blockSignals(True)
            self.y_span_spin.setValue(self.y_half_span_mv)
            self.y_span_spin.blockSignals(False)

        if sync_scrollbar and hasattr(self, "y_scrollbar"):
            self.y_scrollbar.blockSignals(True)
            page_step = max(20, int(round(self.y_half_span_mv * 200)))
            self.y_scrollbar.setPageStep(page_step)
            self.y_scrollbar.setValue(int(round(-self.y_center_mv * 100.0)))
            self.y_scrollbar.blockSignals(False)

        man_y = self._get_manual_flag_y_pos()
        pred_y = self._get_pred_flag_y_pos()
        for flag in self.flag_items:
            target_y = pred_y if flag.is_predicted else man_y
            flag.setPos(flag.pt.time_sec, target_y)

    # --- Clear / Compare / Manage Manual vs. Predicted .ANA Tracks ---

    def _on_ana_view_mode_changed(self):
        self.ana_view_mode = self.ana_view_combo.currentData()
        self.refresh_annotation_overlays()

    def clear_manual_annotations(self):
        if len(self.time_data) > 0:
            self.annotations = [
                AnnotationPoint(1, float(self.time_data[0]), float(self.volt_data[0])),
                AnnotationPoint(12, float(self.time_data[-1]), 0.0)
            ]
        else:
            self.annotations = []
        self.refresh_annotation_overlays()

    def clear_predicted_annotations(self):
        self.predicted_annotations.clear()
        self.refresh_annotation_overlays()

    def accept_predictions_to_manual(self):
        if not self.predicted_annotations:
            QMessageBox.information(self, "No Predictions", "Run AI inference or load a Predicted .ANA file first.")
            return
        self.annotations = [
            AnnotationPoint(pt.code, pt.time_sec, pt.voltage) for pt in self.predicted_annotations
        ]
        self.refresh_annotation_overlays()
        QMessageBox.information(
            self, "Predictions Accepted",
            f"Copied {len(self.annotations)} predicted markers into the editable Manual .ANA track."
        )

    def load_predicted_ana_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Predicted .ANA File", self.data_dir, "ANA Files (*.ANA *.ana *.txt);;All Files (*)"
        )
        if path:
            pts = EPGFileHandler.load_ana(path)
            if not pts:
                QMessageBox.warning(self, "Empty .ANA File", f"Could not parse any valid rows from:\n{path}")
                return
            self.predicted_annotations = pts
            self.ana_view_combo.setCurrentIndex(0)
            self.refresh_annotation_overlays()

    @staticmethod
    def _lookup_state_at_time(pts: List[AnnotationPoint], t_sec: float) -> Tuple[str, str, float]:
        if not pts:
            return "--", "#37474F", 0.0
        active_code = pts[0].code
        min_delta = float("inf")
        for p in pts:
            if p.code in END_CODES:
                continue
            d = abs(p.time_sec - t_sec)
            if d < min_delta:
                min_delta = d
            if p.time_sec <= t_sec + 1e-4:
                active_code = p.code
        lookup_code = 8 if active_code == 3 else active_code
        spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(active_code), "color": "#FFFFFF"})
        return spec["name"], spec["color"], (min_delta if np.isfinite(min_delta) else 0.0)

    def open_evaluation_suite_dialog(self, run_dir: Optional[str] = None):
        if run_dir is None:
            ckpt = self.trained_model_combo.currentData()
            if ckpt:
                run_dir = os.path.dirname(ckpt)
        dlg = EvaluationSuiteDialog(self, initial_run_dir=run_dir)
        dlg.exec()

    # --- Training & Directory Management ---

    def browse_training_data_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Training Data Folder", self.train_data_edit.text())
        if folder:
            self.train_data_edit.setText(folder)
            self.data_dir = folder
            self.refresh_dataset_summary()

    def browse_models_output_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Models Output Directory", self.models_dir_edit.text())
        if folder:
            self.models_dir_edit.setText(folder)
            self.models_dir = folder
            self.refresh_trained_models_list()

    def refresh_dataset_summary(self):
        folder = self.train_data_edit.text().strip()
        paired = discover_paired_recordings(folder)
        if not paired:
            self.dataset_summary_lbl.setText("0 paired recordings found")
            self.dataset_summary_lbl.setStyleSheet("color: #FFB74D; font-weight: bold;")
        else:
            total_pts = sum(p.num_transitions for p in paired)
            names_preview = ", ".join(p.base_name for p in paired[:3])
            if len(paired) > 3:
                names_preview += ", ..."
            self.dataset_summary_lbl.setText(
                f"{len(paired)} paired recording(s) ({total_pts:,} markers) [{names_preview}]"
            )
            self.dataset_summary_lbl.setStyleSheet("color: #81C784; font-weight: bold;")

    def start_training_session(self):
        data_folder = self.train_data_edit.text().strip()
        models_folder = self.models_dir_edit.text().strip()
        run_name = self.model_name_edit.text().strip() or "epg_model"
        arch = self.train_arch_combo.currentData()

        self.refresh_dataset_summary()
        paired = discover_paired_recordings(data_folder)
        if not paired:
            QMessageBox.warning(
                self,
                "No Paired Training Data",
                f"No valid paired recordings (.D01/.csv + matching .ANA) were found in:\n{data_folder}"
            )
            return

        resume_ckpt = self.resume_ckpt_combo.currentData() if self.resume_chk.isChecked() else None

        self.batch_steps_x.clear()
        self.batch_loss_y.clear()
        self.train_epochs_x.clear()
        self.train_loss_y.clear()
        self.val_loss_y.clear()
        self.val_f1_y.clear()
        self.batch_loss_curve.setData([], [])
        self.train_loss_curve.setData([], [])
        self.val_loss_curve.setData([], [])
        self.val_f1_curve.setData([], [])
        self.best_ckpt_marker.setData([], [])

        self.start_train_btn.setEnabled(False)
        self.stop_train_btn.setEnabled(True)
        self.train_progress.setValue(0)
        self.train_status_lbl.setText("Preparing recordings & building windows...")

        self.train_worker = TrainingWorkerThread(
            data_dir=data_folder,
            models_root_dir=models_folder,
            run_name=run_name,
            arch=arch,
            fs=self.fs,
            window_samples=self.win_spin.value(),
            stride_samples=self.stride_spin.value(),
            val_split=self.val_split_spin.value(),
            split_mode=self.split_mode_combo.currentData(),
            epochs=self.epochs_spin.value(),
            batch_size=self.batch_spin.value(),
            lr=self.lr_spin.value(),
            weight_decay=self.wd_spin.value(),
            patience=self.patience_spin.value(),
            base_channels=self.base_ch_combo.currentData(),
            tcn_blocks=self.tcn_blocks_spin.value(),
            macro_dim=self.macro_dim_combo.currentData(),
            transformer_layers=self.tf_layers_spin.value(),
            transformer_heads=self.tf_heads_combo.currentData(),
            dropout=self.dropout_spin.value(),
            class_weight_power=self.cw_power_spin.value(),
            use_grammar_loss=self.grammar_loss_chk.isChecked(),
            grammar_loss_weight=self.grammar_weight_spin.value(),
            lr_scheduler_type=self.sched_combo.currentData(),
            checkpoint_metric=self.ckpt_metric_combo.currentData(),
            resume_ckpt_path=resume_ckpt,
            experiment_notes=self.exp_notes_edit.text().strip(),
            seed=self.seed_spin.value()
        )
        self.train_worker.dataset_loaded_info.connect(lambda msg: self.ai_log.append(msg))
        self.train_worker.progress_updated.connect(self._on_train_batch_progress)
        self.train_worker.live_batch_loss.connect(self._on_live_batch_loss)
        self.train_worker.epoch_completed.connect(self._on_train_epoch_completed)
        self.train_worker.training_finished.connect(self._on_training_finished)
        self.train_worker.training_failed.connect(self._on_training_failed)
        self.train_worker.start()

    def stop_training_session(self):
        if self.train_worker and self.train_worker.isRunning():
            self.train_status_lbl.setText("Stopping after current batch & saving checkpoint...")
            self.train_worker.request_stop()

    def _on_train_batch_progress(self, step: int, total: int, msg: str):
        pct = int(round((step / max(1, total)) * 100))
        self.train_progress.setValue(pct)
        self.train_status_lbl.setText(msg)

    def _on_live_batch_loss(self, frac_epoch: float, ema_loss: float):
        self.batch_steps_x.append(frac_epoch)
        self.batch_loss_y.append(ema_loss)
        self.batch_loss_curve.setData(self.batch_steps_x, self.batch_loss_y)

    def _on_train_epoch_completed(
        self, epoch: int, tr_loss: float, val_loss: float, val_f1: float, best_ep: int, best_val_loss: float
    ):
        self.train_epochs_x.append(epoch)
        self.train_loss_y.append(tr_loss)
        self.val_loss_y.append(val_loss)
        self.val_f1_y.append(val_f1)

        self.train_loss_curve.setData(self.train_epochs_x, self.train_loss_y)
        self.val_loss_curve.setData(self.train_epochs_x, self.val_loss_y)
        self.val_f1_curve.setData(self.train_epochs_x, self.val_f1_y)
        self.best_ckpt_marker.setData([best_ep], [best_val_loss])

        self.train_status_lbl.setText(
            f"Ep {epoch}: Train={tr_loss:.4f} | Val={val_loss:.4f} | Val F1={val_f1:.3f} [★ Best: Ep {best_ep}]"
        )

    def _on_training_finished(
        self, run_dir: str, best_val_loss: float, best_epoch: int, stopped_early: bool, eval_metrics: dict
    ):
        self.start_train_btn.setEnabled(True)
        self.stop_train_btn.setEnabled(False)
        self.train_progress.setValue(100)
        stop_tag = f"Early Stopped (Kept Ep {best_epoch})" if stopped_early else f"Best Ep {best_epoch}"

        or_pct = float(eval_metrics.get("overlap_rate_or", 0.0)) * 100.0
        miou_pct = float(eval_metrics.get("mean_iou", 0.0)) * 100.0
        ev50_pct = float(eval_metrics.get("event_f1_50", 0.0)) * 100.0

        self.train_status_lbl.setText(
            f"Done! {stop_tag} | OR: {or_pct:.1f}% | mIoU: {miou_pct:.1f}% | Event F1@50: {ev50_pct:.1f}%"
        )
        self.ai_log.append(
            f"[Training Complete] {stop_tag}\n"
            f"  • DiscoEPG Overlap Rate (OR): {or_pct:.2f}%\n"
            f"  • Mean IoU: {miou_pct:.2f}% | Event F1@50%: {ev50_pct:.2f}%\n"
            f"  • Saved artifacts to: {run_dir}\n"
        )
        self.refresh_trained_models_list()

        if self.auto_eval_chk.isChecked():
            self.open_evaluation_suite_dialog(run_dir=run_dir)

    def _on_training_failed(self, err_msg: str):
        self.start_train_btn.setEnabled(True)
        self.stop_train_btn.setEnabled(False)
        self.train_status_lbl.setText("Training failed.")
        QMessageBox.critical(self, "Training Error", f"Training failed:\n{err_msg}")

    # --- Trained Model Discovery & Inference ---

    def refresh_trained_models_list(self):
        self.trained_model_combo.clear()
        self.resume_ckpt_combo.blockSignals(True)
        self.resume_ckpt_combo.clear()

        models_root = self.models_dir_edit.text().strip()
        if os.path.isdir(models_root):
            subdirs = sorted(
                [os.path.join(models_root, d) for d in os.listdir(models_root) if os.path.isdir(os.path.join(models_root, d))],
                reverse=True
            )
            for run_dir in subdirs:
                best_pt = os.path.join(run_dir, "best_model.pt")
                if os.path.isfile(best_pt):
                    name = os.path.basename(run_dir)
                    self.trained_model_combo.addItem(name, best_pt)
                    self.resume_ckpt_combo.addItem(f"{name}/best_model.pt", best_pt)

        self.resume_ckpt_combo.blockSignals(False)

        if self.trained_model_combo.count() == 0:
            self.model_info_lbl.setText("No trained models found in models/ yet.")

    def _on_selected_model_changed(self, idx: int):
        ckpt_path = self.trained_model_combo.currentData()
        if not ckpt_path or not os.path.isfile(ckpt_path):
            return
        run_dir = os.path.dirname(ckpt_path)
        cfg_path = os.path.join(run_dir, "training_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                best_ep = cfg.get("best_epoch", "?")
                best_or = cfg.get("best_val_overlap_rate_or", "?")
                or_str = f"{float(best_or) * 100.0:.1f}%" if isinstance(best_or, (int, float)) else str(best_or)
                best_vf1 = cfg.get("best_val_macro_f1", "?")
                best_ev50 = cfg.get("best_val_event_f1_50", "?")
                arch = cfg.get("architecture", "spectral_zoom_net")
                extra_spec = (
                    f"TCN={cfg.get('tcn_blocks', 4)}, MacroDim={cfg.get('macro_dim', 64)}"
                    if arch == "spectral_zoom_net"
                    else f"Layers={cfg.get('transformer_layers', 2)}, Heads={cfg.get('transformer_heads', 4)}"
                )
                self.model_info_lbl.setText(
                    f"Checkpoint: {os.path.basename(run_dir)} (Epoch {best_ep})\n"
                    f"  • Val OR: {or_str} | Macro F1: {best_vf1} | Event F1@50: {best_ev50}\n"
                    f"  • Arch: {arch} (ch={cfg.get('base_channels', 32)}, {extra_spec}) | "
                    f"Win: {cfg.get('window_samples')} samples"
                )
            except Exception:
                pass

    def trigger_ai_inference_on_current(self):
        if len(self.volt_data) == 0:
            QMessageBox.warning(self, "No Signal", "Please open an EPG signal file first.")
            return
        ckpt_path = self.trained_model_combo.currentData()
        fallback_arch = self.train_arch_combo.currentData()
        use_viterbi = self.viterbi_grammar_chk.isChecked()
        p_scale = self.persistence_spin.value()
        min_dur = self.min_bout_spin.value()
        self.ai_log.append(
            f"[Inference] Running checkpoint "
            f"(Viterbi={use_viterbi}, Persistence={p_scale:.1f}, MinBout={min_dur:.1f}s)..."
        )

        self.inf_worker = InferenceWorkerThread(
            voltage=self.volt_data,
            fs=self.fs,
            time_offset_sec=self.time_offset_sec,
            ckpt_path=ckpt_path,
            fallback_arch=fallback_arch,
            min_duration_sec=min_dur,
            persistence_scale=p_scale,
            use_viterbi_grammar=use_viterbi
        )
        self.inf_worker.finished_inference.connect(self._on_ai_inference_complete)
        self.inf_worker.failed_inference.connect(lambda e: QMessageBox.critical(self, "Inference Error", e))
        self.inf_worker.start()

    def _on_ai_inference_complete(self, predicted_points: list, model_label: str):
        self.predicted_annotations = predicted_points
        self.ana_view_combo.setCurrentIndex(0)
        self.refresh_annotation_overlays()
        self.ai_log.append(
            f"[Inference Complete] {model_label}: {len(predicted_points)} transitions predicted."
        )

    def run_batch_folder_inference(self):
        ckpt_path = self.trained_model_combo.currentData()
        if not ckpt_path or not os.path.isfile(ckpt_path):
            QMessageBox.warning(self, "No Trained Model", "Please train and select a model in 'models/' first.")
            return

        target_dir = QFileDialog.getExistingDirectory(
            self, "Select Folder of EPG Recordings for Batch Prediction", self.data_dir
        )
        if not target_dir:
            return

        try:
            model, payload = load_trained_checkpoint(ckpt_path)
            cfg = payload.get("config", {})
            hp = payload.get("resolved_hparams", {})
            arch = hp.get("arch", payload.get("arch", cfg.get("architecture", "spectral_zoom_net")))
            win_samples = int(cfg.get("window_samples", 12000))
            use_viterbi = self.viterbi_grammar_chk.isChecked()
            p_scale = self.persistence_spin.value()
            min_dur = self.min_bout_spin.value()

            files = sorted([
                f for f in os.listdir(target_dir)
                if os.path.splitext(f)[1].lower() in [".d01", ".csv", ".txt", ".dat"]
            ])
            count = 0
            for fname in files:
                fpath = os.path.join(target_dir, fname)
                seq_paths, _, _ = EPGFileHandler.get_hourly_sequence(fpath)
                if len(seq_paths) > 1:
                    t_arr, v_arr = EPGFileHandler.load_stitched_sequence(seq_paths, fs=self.fs)
                else:
                    t_arr, v_arr = EPGFileHandler.load_signal(fpath, fs=self.fs)
                dense = run_sliding_inference(
                    model, v_arr, arch=arch, fs=self.fs, window_samples=win_samples,
                    use_viterbi_grammar=use_viterbi, persistence_scale=p_scale
                )
                pts = EPGFileHandler.dense_labels_to_points(
                    dense, v_arr, fs=self.fs, min_duration_sec=min_dur
                )
                out_ana = os.path.splitext(fpath)[0] + "_pred.ANA"
                EPGFileHandler.save_ana(out_ana, pts, float(t_arr[-1]))
                self.ai_log.append(f"[Batch Saved] {os.path.basename(out_ana)} ({len(pts)} transitions)")
                count += 1

            QMessageBox.information(
                self, "Batch Inference Complete", f"Generated {count} '_pred.ANA' files in:\n{target_dir}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Batch Inference Error", str(exc))

    # --- Signal Navigation & Annotation Methods ---

    def set_annotation_cursor_mode(self, mode: str):
        self.annotation_cursor_mode = mode
        self._update_cursor_status_label()

    def configure_sampling_rate(self, menu_action: QAction):
        new_fs, ok = QInputDialog.getInt(
            self, "Sampling Rate Settings", "Enter EPG Recording Sampling Rate (Hz):",
            value=self.fs, min=1, max=20000, step=10
        )
        if ok and new_fs != self.fs:
            self.fs = new_fs
            menu_action.setText(f"Set Sampling Rate (Current: {self.fs} Hz)...")
            if self.current_file_path:
                self.load_specific_file(self.current_file_path)

    def toggle_stitch_all_hours(self, checked: bool):
        self.stitch_all_hours = checked
        if self.current_file_path:
            self.load_specific_file(self.current_file_path)

    def _update_cursor_status_label(self):
        self.cursor_label.setText(
            f"Static: {self.static_cursor_time_sec:.2f} s | Hover: {self.cursor_time_sec:.2f} s"
        )

    def _refresh_plots_and_table(self):
        if len(self.time_data) == 0:
            return
        min_t = float(self.time_data[0])
        max_t = float(self.time_data[-1])
        total_span = max(1.0, max_t - min_t)

        step = max(1, len(self.time_data) // 180000)
        self.overview_curve.setData(self.time_data[::step], self.volt_data[::step])
        self.main_curve.setData(self.time_data, self.volt_data)

        self.main_plot.setLimits(xMin=min_t, xMax=max_t, minXRange=1.0, maxXRange=total_span)
        self.overview_widget.setLimits(xMin=min_t, xMax=max_t, minXRange=total_span, maxXRange=total_span)
        self.overview_widget.setXRange(min_t, max_t, padding=0)
        self.view_region.setBounds([min_t, max_t])

        initial_end = min(min_t + 300.0, max_t)
        self.view_region.blockSignals(True)
        self.view_region.setRegion([min_t, initial_end])
        self.view_region.blockSignals(False)
        self.main_plot.setXRange(min_t, initial_end, padding=0)

        self.cursor_time_sec = min_t
        self.static_cursor_time_sec = min_t
        self.vline.setPos(min_t)
        self.static_vline.setPos(min_t)
        self.static_vline.label.setText(f"{min_t:.2f} s")
        self._update_cursor_status_label()

        self._apply_y_bounds(sync_scrollbar=True, sync_spinbox=True)
        self.refresh_annotation_overlays()
        self.take_spectrogram_snapshot()

    def _on_overview_clicked(self, event):
        if event.button() != Qt.MouseButton.LeftButton or len(self.time_data) == 0:
            return
        pos = event.scenePos()
        if not self.overview_widget.sceneBoundingRect().contains(pos):
            return

        mouse_point = self.overview_widget.plotItem.vb.mapSceneToView(pos)
        click_x = float(mouse_point.x())
        rmin, rmax = self.view_region.getRegion()

        if click_x < rmin or click_x > rmax or event.double():
            width = rmax - rmin
            min_t = float(self.time_data[0])
            max_t = float(self.time_data[-1])
            new_min = float(np.clip(click_x - (width / 2.0), min_t, max(min_t, max_t - width)))
            new_max = min(max_t, new_min + width)
            self.view_region.setRegion([new_min, new_max])
            event.accept()

    def _on_mouse_moved_throttled(self, evt):
        if not evt:
            return
        self._on_mouse_moved(evt[0])

    def _on_mouse_moved(self, pos):
        if len(self.time_data) == 0:
            return
        if self.main_plot.sceneBoundingRect().contains(pos):
            mouse_point = self.main_plot.plotItem.vb.mapSceneToView(pos)
            min_t = float(self.time_data[0])
            max_t = float(self.time_data[-1])
            new_t = float(np.clip(mouse_point.x(), min_t, max_t))
            if abs(new_t - self.cursor_time_sec) >= 0.005:
                self.cursor_time_sec = new_t
                self.vline.setPos(self.cursor_time_sec)
                self._update_cursor_status_label()

    def _on_main_plot_clicked(self, event):
        if event.button() != Qt.MouseButton.LeftButton or len(self.time_data) == 0:
            return
        if event.isAccepted():
            return

        pos = event.scenePos()
        for item in self.main_plot.scene().items(pos):
            if isinstance(item, DraggableAnnotationFlag) or item in self.marker_lines:
                return

        if self.main_plot.sceneBoundingRect().contains(pos):
            mouse_point = self.main_plot.plotItem.vb.mapSceneToView(pos)
            min_t = float(self.time_data[0])
            max_t = float(self.time_data[-1])
            self.static_cursor_time_sec = float(np.clip(mouse_point.x(), min_t, max_t))
            self.static_vline.setPos(self.static_cursor_time_sec)
            self.static_vline.label.setText(f"{self.static_cursor_time_sec:.2f} s")
            self._update_cursor_status_label()

    def _sync_main_plot_from_overview(self):
        rmin, rmax = self.view_region.getRegion()
        self.main_plot.blockSignals(True)
        self.main_plot.setXRange(rmin, rmax, padding=0)
        self.main_plot.blockSignals(False)

    def _sync_overview_from_main_plot(self, window, view_range):
        if len(self.time_data) == 0:
            return
        if isinstance(view_range[0], (list, tuple, np.ndarray)):
            rmin, rmax = float(view_range[0][0]), float(view_range[0][1])
        else:
            rmin, rmax = float(view_range[0]), float(view_range[1])

        min_t = float(self.time_data[0])
        max_t = float(self.time_data[-1])
        rmin = max(min_t, rmin)
        rmax = min(max_t, rmax)

        self.view_region.blockSignals(True)
        self.view_region.setRegion([rmin, rmax])
        self.view_region.blockSignals(False)

        if self.stitch_all_hours and len(self.hourly_files) > 1:
            center_hr = int(np.clip(((rmin + rmax) * 0.5) // 3600.0, 0, len(self.hourly_files) - 1))
            if center_hr != self.current_hour_idx:
                self.current_hour_idx = center_hr
                self.prev_hour_btn.setEnabled(self.current_hour_idx > 0)
                self.next_hour_btn.setEnabled(self.current_hour_idx + 1 < len(self.hourly_files))
                ext_str = os.path.splitext(self.hourly_files[self.current_hour_idx])[1]
                self.hour_status_label.setText(f"Hour {self.current_hour_idx + 1}/{len(self.hourly_files)} ({ext_str})")

    def add_annotation_at_active_cursor(self, code: int):
        if len(self.time_data) == 0:
            return
        target_t = (
            self.static_cursor_time_sec
            if self.annotation_cursor_mode == "static"
            else self.cursor_time_sec
        )
        rel_idx = int(round((target_t - float(self.time_data[0])) * self.fs))
        idx = min(len(self.volt_data) - 1, max(0, rel_idx))
        volt = float(self.volt_data[idx])
        self.annotations.append(
            AnnotationPoint(code=code, time_sec=round(target_t, 2), voltage=volt)
        )
        self.annotations = EPGFileHandler.deduplicate_consecutive_points(self.annotations)
        self.refresh_annotation_overlays()

    def on_annotation_marker_dragged(
        self,
        pt: AnnotationPoint,
        marker_line: pg.InfiniteLine,
        flag_item: DraggableAnnotationFlag,
        new_time_sec: float,
        is_finish: bool = False
    ):
        if len(self.time_data) == 0:
            return

        min_t = float(self.time_data[0])
        max_t = float(self.time_data[-1])
        clamped_t = round(float(np.clip(new_time_sec, min_t, max_t)), 2)

        rel_idx = int(round((clamped_t - min_t) * self.fs))
        idx = min(len(self.volt_data) - 1, max(0, rel_idx))

        pt.time_sec = clamped_t
        pt.voltage = float(self.volt_data[idx])

        marker_line.blockSignals(True)
        marker_line.setPos(clamped_t)
        marker_line.blockSignals(False)
        flag_item.setPos(clamped_t, self._get_manual_flag_y_pos())

        self.cursor_label.setText(f"Dragging [{pt.label}] -> {clamped_t:.2f} s ({pt.voltage:.2f} mV)")

        pt_idx = self._pt_to_region_idx.get(id(pt), -1)
        if 0 <= pt_idx < len(self.region_items):
            curr_reg = self.region_items[pt_idx]
            _, curr_end = curr_reg.getRegion()
            if clamped_t < curr_end:
                curr_reg.setRegion([clamped_t, curr_end])
            if pt_idx > 0:
                prev_reg = self.region_items[pt_idx - 1]
                prev_start, _ = prev_reg.getRegion()
                if prev_start < clamped_t:
                    prev_reg.setRegion([prev_start, clamped_t])

        if is_finish:
            self.annotations.sort(key=lambda p: p.time_sec)
            self.refresh_annotation_overlays()
            self._update_cursor_status_label()

    def delete_selected_annotation(self):
        row = self.ana_table.currentRow()
        active_list = self.predicted_annotations if self.ana_view_mode == "predicted" else self.annotations
        if 0 <= row < len(active_list):
            del active_list[row]
            self.refresh_annotation_overlays()

    def _on_ana_table_cell_clicked(self, row: int, col: int):
        if col == 2:
            self._jump_to_annotation_row(row, col)

    def _jump_to_annotation_row(self, row: int, col: int):
        active_list = self.predicted_annotations if self.ana_view_mode == "predicted" else self.annotations
        if 0 <= row < len(active_list) and len(self.time_data) > 0:
            t_center = active_list[row].time_sec
            min_t = float(self.time_data[0])
            max_t = float(self.time_data[-1])
            self.static_cursor_time_sec = float(np.clip(t_center, min_t, max_t))
            self.static_vline.setPos(self.static_cursor_time_sec)
            self.static_vline.label.setText(f"{self.static_cursor_time_sec:.2f} s")
            self._update_cursor_status_label()

            rmin, rmax = self.view_region.getRegion()
            curr_width = max(30.0, min(600.0, rmax - rmin))
            new_start = max(min_t, t_center - 0.25 * curr_width)
            new_end = min(max_t, new_start + curr_width)
            self.main_plot.setXRange(new_start, new_end, padding=0)
            self.take_spectrogram_snapshot()

    def refresh_annotation_overlays(self):
        self.main_plot.setUpdatesEnabled(False)
        self.ana_table.setUpdatesEnabled(False)
        self.ana_table.blockSignals(True)
        try:
            for item in self.region_items:
                self.main_plot.removeItem(item)
            for line in self.marker_lines:
                self.main_plot.removeItem(line)
            for flag in self.flag_items:
                self.main_plot.removeItem(flag)

            self.region_items.clear()
            self.marker_lines.clear()
            self.flag_items.clear()
            self._pt_to_region_idx.clear()

            self.annotations.sort(key=lambda p: p.time_sec)
            self.predicted_annotations.sort(key=lambda p: p.time_sec)

            min_t = float(self.time_data[0]) if len(self.time_data) else 0.0
            max_t = float(self.time_data[-1]) if len(self.time_data) else 28800.0
            man_flag_y = self._get_manual_flag_y_pos()
            pred_flag_y = self._get_pred_flag_y_pos()

            table_pts = self.predicted_annotations if self.ana_view_mode == "predicted" else self.annotations
            show_pred_col = self.show_pred_col_chk.isChecked()
            self.ana_table.setColumnHidden(4, not show_pred_col)
            self.ana_table.setColumnHidden(5, not show_pred_col)
            self.ana_table.setRowCount(len(table_pts))

            bold_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
            black_qcolor = QColor("#000000")
            start_qcolor = QColor("#4FC3F7")

            for i, pt in enumerate(table_pts):
                next_t = table_pts[i + 1].time_sec if (i + 1) < len(table_pts) else max_t
                dur = max(0.0, next_t - pt.time_sec)
                lookup_code = 8 if pt.code == 3 else (12 if pt.code in END_CODES else pt.code)
                spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(pt.code), "color": "#FFFFFF"})

                self.ana_table.setItem(i, 0, QTableWidgetItem(str(pt.code)))
                name_item = QTableWidgetItem(spec["name"])
                name_item.setBackground(QColor(spec["color"]))
                name_item.setForeground(black_qcolor)
                self.ana_table.setItem(i, 1, name_item)

                start_item = QTableWidgetItem(f"{pt.time_sec:.2f}")
                start_item.setForeground(start_qcolor)
                start_item.setFont(bold_font)
                start_item.setToolTip("Click to jump view to this timestamp")
                self.ana_table.setItem(i, 2, start_item)

                self.ana_table.setItem(i, 3, QTableWidgetItem(f"{dur:.2f}"))

                if show_pred_col:
                    pred_name, pred_color, delta_s = self._lookup_state_at_time(
                        self.predicted_annotations, pt.time_sec + 0.05
                    )
                    p_item = QTableWidgetItem(pred_name)
                    if pred_name != "--":
                        p_item.setBackground(QColor(pred_color))
                        p_item.setForeground(black_qcolor)
                    self.ana_table.setItem(i, 4, p_item)
                    d_str = f"Δ {delta_s:.2f}s" if self.predicted_annotations else "--"
                    self.ana_table.setItem(i, 5, QTableWidgetItem(d_str))

            # 1. Draw Manual .ANA Overlays
            if self.ana_view_mode in ("compare", "manual") and len(self.time_data) > 0:
                for i, pt in enumerate(self.annotations):
                    next_t = self.annotations[i + 1].time_sec if (i + 1) < len(self.annotations) else max_t
                    lookup_code = 8 if pt.code == 3 else (12 if pt.code in END_CODES else pt.code)
                    spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(pt.code), "color": "#FFFFFF"})

                    if pt.code not in END_CODES and min_t <= pt.time_sec <= max_t:
                        c = QColor(spec["color"])
                        c.setAlpha(35)
                        reg_end = min(max_t, max(pt.time_sec, next_t))
                        span_vals = (
                            (0.50, 1.0)
                            if (self.ana_view_mode == "compare" and self.predicted_annotations)
                            else (0.0, 1.0)
                        )
                        reg = pg.LinearRegionItem(
                            [pt.time_sec, reg_end], brush=pg.mkBrush(c), movable=False, span=span_vals
                        )
                        reg.setZValue(-10)
                        self.main_plot.addItem(reg, ignoreBounds=True)
                        self._pt_to_region_idx[id(pt)] = len(self.region_items)
                        self.region_items.append(reg)

                        line = pg.InfiniteLine(
                            pos=pt.time_sec,
                            angle=90,
                            movable=True,
                            bounds=[min_t, max_t],
                            pen=pg.mkPen(spec["color"], width=2),
                            hoverPen=pg.mkPen("#FFFFFF", width=2)
                        )
                        line.setZValue(20)
                        self.main_plot.addItem(line, ignoreBounds=True)

                        flag = DraggableAnnotationFlag(pt, line, self, is_predicted=False)
                        flag.setPos(pt.time_sec, man_flag_y)
                        self.main_plot.addItem(flag, ignoreBounds=True)

                        line.sigDragged.connect(
                            lambda ln=line, p=pt, fl=flag: self.on_annotation_marker_dragged(
                                p, ln, fl, float(ln.value()), is_finish=False
                            )
                        )
                        line.sigPositionChangeFinished.connect(
                            lambda ln=line, p=pt, fl=flag: self.on_annotation_marker_dragged(
                                p, ln, fl, float(ln.value()), is_finish=True
                            )
                        )

                        self.marker_lines.append(line)
                        self.flag_items.append(flag)

            # 2. Draw Predicted .ANA Overlays
            if self.ana_view_mode in ("compare", "predicted") and self.predicted_annotations and len(self.time_data) > 0:
                for i, pt in enumerate(self.predicted_annotations):
                    next_t = (
                        self.predicted_annotations[i + 1].time_sec
                        if (i + 1) < len(self.predicted_annotations)
                        else max_t
                    )
                    lookup_code = 8 if pt.code == 3 else (12 if pt.code in END_CODES else pt.code)
                    spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(pt.code), "color": "#FFFFFF"})

                    if pt.code not in END_CODES and min_t <= pt.time_sec <= max_t:
                        c = QColor(spec["color"])
                        c.setAlpha(45)
                        reg_end = min(max_t, max(pt.time_sec, next_t))
                        span_vals = (0.0, 0.48) if self.ana_view_mode == "compare" else (0.0, 1.0)
                        reg = pg.LinearRegionItem(
                            [pt.time_sec, reg_end], brush=pg.mkBrush(c), movable=False, span=span_vals
                        )
                        reg.setZValue(-9)
                        self.main_plot.addItem(reg, ignoreBounds=True)
                        self.region_items.append(reg)

                        line = pg.InfiniteLine(
                            pos=pt.time_sec,
                            angle=90,
                            movable=False,
                            pen=pg.mkPen(spec["color"], width=1, style=Qt.PenStyle.DashDotLine)
                        )
                        line.setZValue(18)
                        self.main_plot.addItem(line, ignoreBounds=True)

                        flag = DraggableAnnotationFlag(pt, line, self, is_predicted=True)
                        flag.setPos(pt.time_sec, pred_flag_y)
                        self.main_plot.addItem(flag, ignoreBounds=True)

                        self.marker_lines.append(line)
                        self.flag_items.append(flag)
        finally:
            self.ana_table.blockSignals(False)
            self.ana_table.setUpdatesEnabled(True)
            self.main_plot.setUpdatesEnabled(True)

    def take_spectrogram_snapshot(self):
        if len(self.volt_data) == 0:
            return

        min_t = float(self.time_data[0])
        max_t = float(self.time_data[-1])
        mode = self.spec_mode_combo.currentData()

        if mode == "static":
            t_start = max(min_t, self.static_cursor_time_sec - 15.0)
            t_end = min(max_t, self.static_cursor_time_sec + 15.0)
        elif mode == "hover":
            t_start = max(min_t, self.cursor_time_sec - 15.0)
            t_end = min(max_t, self.cursor_time_sec + 15.0)
        else:
            view_x = self.main_plot.viewRange()[0]
            t_start = max(min_t, float(view_x[0]))
            t_end = min(max_t, float(view_x[1]))

        s_idx = max(0, int(round((t_start - min_t) * self.fs)))
        e_idx = min(len(self.volt_data), int(round((t_end - min_t) * self.fs)))
        n_pts = e_idx - s_idx
        if n_pts < 32:
            return

        segment = np.nan_to_num(
            self.volt_data[s_idx:e_idx].astype(np.float64),
            nan=0.0, posinf=0.0, neginf=0.0
        )
        segment = segment - np.mean(segment)

        nperseg = int(np.clip(n_pts // 120, 64, 1024))
        noverlap = int(nperseg * 0.75)
        nfft = max(512, nperseg)

        f, t_spec, Sxx = sp_signal.spectrogram(
            segment, fs=self.fs, nperseg=nperseg, noverlap=noverlap, nfft=nfft, scaling="density"
        )
        freq_mask = f <= 25.0
        f_sub = f[freq_mask]
        Sxx_sub = np.maximum(Sxx[freq_mask, :], 1e-12)
        Sxx_dB = 10.0 * np.log10(Sxx_sub)

        vmin, vmax = np.percentile(Sxx_dB, [5, 99])
        if vmax <= vmin:
            vmax = vmin + 1.0

        self.spec_img.setImage(Sxx_dB.T, autoLevels=False, levels=(float(vmin), float(vmax)))
        self.spec_img.setRect(t_start, 0.0, max(0.01, t_end - t_start), float(f_sub[-1]))
        self.spec_plot.setXRange(t_start, t_end, padding=0)
        self.spec_plot.setYRange(0.0, float(f_sub[-1]), padding=0)
        self.spec_plot.setTitle(
            f"Spectrogram (0–25 Hz): {t_start:.2f} s – {t_end:.2f} s"
        )

    def load_specific_file(self, path: str):
        try:
            self.current_file_path = path
            self.predicted_annotations.clear()
            self.hourly_files, self.current_hour_idx, self.current_hour_num = (
                EPGFileHandler.get_hourly_sequence(path)
            )

            if self.stitch_all_hours and len(self.hourly_files) > 1:
                self.time_offset_sec = 0.0
                self.time_data, self.volt_data = EPGFileHandler.load_stitched_sequence(
                    self.hourly_files, fs=self.fs
                )
            else:
                self.time_offset_sec = (self.current_hour_num - 1) * 3600.0
                self.time_data, self.volt_data = EPGFileHandler.load_signal(
                    path, fs=self.fs, time_offset_sec=self.time_offset_sec
                )

            total_hrs = len(self.hourly_files)
            self.prev_hour_btn.setEnabled(self.current_hour_idx > 0)
            self.next_hour_btn.setEnabled(self.current_hour_idx + 1 < total_hrs)
            ext_str = os.path.splitext(self.hourly_files[self.current_hour_idx])[1]
            self.hour_status_label.setText(
                f"Hour {self.current_hour_idx + 1}/{total_hrs} ({ext_str})"
            )

            base_no_ext = os.path.splitext(path)[0]
            dir_name = os.path.dirname(path) or "."
            base_only = os.path.basename(base_no_ext)

            loaded_ana = False
            if os.path.isdir(dir_name):
                for fname in os.listdir(dir_name):
                    f_base, f_ext = os.path.splitext(fname)
                    if f_base.lower() == base_only.lower() and f_ext.lower() == ".ana":
                        pts = EPGFileHandler.load_ana(os.path.join(dir_name, fname))
                        if pts:
                            self.annotations = pts
                            loaded_ana = True
                            break

            if not loaded_ana:
                self.annotations = [
                    AnnotationPoint(1, float(self.time_data[0]), float(self.volt_data[0])),
                    AnnotationPoint(12, float(self.time_data[-1]), 0.0)
                ]

            full_file_str = (
                f"{os.path.basename(base_no_ext)} ({len(self.volt_data):,} samples, "
                f"{self.time_data[0]:.0f}s–{self.time_data[-1]:.0f}s | {len(self.annotations)} markers)"
            )
            self.file_label.setText(full_file_str)
            self.file_label.setToolTip(full_file_str)

            self._refresh_plots_and_table()
        except Exception as exc:
            QMessageBox.critical(self, "Error Loading File", f"Could not load {path}:\n{exc}")

    def load_prev_hour(self):
        if self.current_hour_idx > 0:
            self.current_hour_idx -= 1
            if self.stitch_all_hours and len(self.hourly_files) > 1:
                t_start = self.current_hour_idx * 3600.0
                self.main_plot.setXRange(t_start, min(float(self.time_data[-1]), t_start + 3600.0), padding=0)
            else:
                self.load_specific_file(self.hourly_files[self.current_hour_idx])

    def load_next_hour(self):
        if self.current_hour_idx + 1 < len(self.hourly_files):
            self.current_hour_idx += 1
            if self.stitch_all_hours and len(self.hourly_files) > 1:
                t_start = self.current_hour_idx * 3600.0
                self.main_plot.setXRange(t_start, min(float(self.time_data[-1]), t_start + 3600.0), padding=0)
            else:
                self.load_specific_file(self.hourly_files[self.current_hour_idx])

    def open_signal_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Raw EPG Recording",
            self.data_dir,
            "EPG Files (*.D01 *.d01 *.D0* *.d0* *.csv *.txt *.dat);;All Files (*)"
        )
        if path:
            self.load_specific_file(path)

    def load_ana_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Stylet+ .ANA File", self.data_dir, "ANA Files (*.ANA *.ana *.txt);;All Files (*)"
        )
        if path:
            pts = EPGFileHandler.load_ana(path)
            if not pts:
                QMessageBox.warning(self, "Empty .ANA File", f"Could not parse any valid rows from:\n{path}")
                return
            self.annotations = pts
            self.refresh_annotation_overlays()
            ana_str = f"Loaded .ANA: {os.path.basename(path)} ({len(pts)} transitions)"
            self.file_label.setText(ana_str)
            self.file_label.setToolTip(ana_str)

    def save_ana_dialog(self):
        default_name = (
            os.path.splitext(self.current_file_path)[0] + ".ANA"
            if self.current_file_path else os.path.join(self.data_dir, "recording.ANA")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Stylet+ .ANA File", default_name, "ANA Files (*.ANA *.ana)"
        )
        if path:
            end_t = float(self.time_data[-1]) if len(self.time_data) else 28800.0
            EPGFileHandler.save_ana(path, self.annotations, end_t)
            self.refresh_dataset_summary()
            QMessageBox.information(self, "Saved", f"Saved {len(self.annotations)} markers to:\n{path}")


def main():
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = EPGAnnotationSuite()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()