import sys
import os
import json
import numpy as np
from scipy import signal as sp_signal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem, QDockWidget,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
    QMessageBox, QHeaderView, QTabWidget, QTextEdit, QSplitter, QInputDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QRectF
from PyQt6.QtGui import (
    QColor, QAction, QActionGroup, QKeySequence, QPainter, QPen, QBrush,
    QFont, QTransform, QPainterPath
)
import pyqtgraph as pg

from .epg_io import EPGFileHandler, AnnotationPoint, WAVEFORM_SPECS
from .models import DiscoCNN1D, EPGUNet1D, ContextEPGNet, run_sliding_inference


class DraggableAnnotationFlag(pg.GraphicsObject):
    """
    A small square waveform flag ('NP', 'C', 'pd', etc.) rendered flush to the LEFT
    of an annotation marker line. Uses an explicit ViewBox pixel-scale QTransform so
    paint(), shape(), and mapFromScene() match across 100% of the flag square.
    """
    def __init__(
        self,
        pt: AnnotationPoint,
        marker_line: pg.InfiniteLine,
        suite: "EPGAnnotationSuite"
    ):
        super().__init__()
        self.pt = pt
        self.marker_line = marker_line
        self.suite = suite

        spec = WAVEFORM_SPECS.get(pt.code, {"name": str(pt.code), "color": "#FFFFFF"})
        self.label_text = spec["name"]
        self.color_hex = spec["color"]

        self.is_hovered = False
        self.is_dragging = False
        self._drag_start_time = pt.time_sec
        self._drag_start_view_x = pt.time_sec

        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setZValue(60)

        self.font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        # 32x24 px square sitting immediately to the left of x=0 (the vertical marker line)
        self.flag_rect = QRectF(-32.0, -12.0, 32.0, 24.0)
        self._sync_pixel_scale()

    def _sync_pixel_scale(self):
        """Scales 1 local flag unit to 1 screen pixel (+X right, +Y down) inside the ViewBox."""
        vb = self.suite.main_plot.plotItem.vb
        if vb is None:
            return
        dx_px, dy_px = vb.viewPixelSize()
        if dx_px > 0 and dy_px > 0:
            self.setTransform(QTransform.fromScale(float(dx_px), -float(dy_px)))

    def viewTransformChanged(self):
        """Automatically called by PyQtGraph whenever the plot pans, zooms, or resizes."""
        self._sync_pixel_scale()

    def boundingRect(self) -> QRectF:
        return QRectF(-35.0, -15.0, 37.0, 30.0)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.flag_rect.adjusted(-2.0, -2.0, 2.0, 2.0))
        return path

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        bg_color = QColor(self.color_hex)
        if self.is_hovered or self.is_dragging:
            bg_color = bg_color.lighter(125)

        border_color = QColor("#FFFFFF") if (self.is_hovered or self.is_dragging) else QColor("#111111")
        painter.setBrush(QBrush(bg_color))
        painter.setPen(QPen(border_color, 1.5))
        painter.drawRoundedRect(self.flag_rect, 4.0, 4.0)

        painter.setFont(self.font)
        painter.setPen(QPen(QColor("#000000")))
        painter.drawText(self.flag_rect, Qt.AlignmentFlag.AlignCenter, self.label_text)

    def hoverEnterEvent(self, ev):
        self.is_hovered = True
        self.update()

    def hoverLeaveEvent(self, ev):
        self.is_hovered = False
        self.update()

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()

    def mouseDragEvent(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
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


class AIWorkerThread(QThread):
    """Background worker for running PyTorch EPG segmentation without locking the GUI."""
    finished_inference = pyqtSignal(list, str)

    def __init__(self, arch: str, voltage: np.ndarray, fs: int = 100, time_offset_sec: float = 0.0):
        super().__init__()
        self.arch = arch
        self.voltage = voltage
        self.fs = fs
        self.time_offset_sec = time_offset_sec

    def run(self):
        if self.arch == "disco_cnn":
            model = DiscoCNN1D(num_classes=7)
        elif self.arch == "unet1d":
            model = EPGUNet1D(num_classes=7)
        else:
            model = ContextEPGNet(num_classes=7)

        dense_preds = run_sliding_inference(model, self.voltage, arch=self.arch, fs=self.fs)
        points = EPGFileHandler.dense_labels_to_points(
            dense_preds,
            self.voltage,
            fs=self.fs,
            min_duration_sec=2.0,
            time_offset_sec=self.time_offset_sec
        )
        self.finished_inference.emit(points, self.arch)


class EPGAnnotationSuite(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EPG-Studio: Electrical Penetration Graph Annotation & AI Suite")
        self.resize(1560, 930)

        # Signal & Recording State
        self.fs: int = 100
        self.cumulative_hour_time: bool = False
        self.time_offset_sec: float = 0.0

        # Default annotation target is the Static Click Cursor ("static" vs "hover")
        self.annotation_cursor_mode: str = "static"

        self.time_data = np.array([], dtype=np.float32)
        self.volt_data = np.array([], dtype=np.float32)
        self.annotations: list[AnnotationPoint] = []

        # Overlay plot items for annotations
        self.region_items: list[pg.LinearRegionItem] = []
        self.marker_lines: list[pg.InfiniteLine] = []
        self.flag_items: list[DraggableAnnotationFlag] = []
        self._pt_to_region_idx: dict[int, int] = {}

        # Cursors: Hover Crosshair + Static Clicked Cursor
        self.cursor_time_sec: float = 0.0
        self.static_cursor_time_sec: float = 0.0

        # Hourly File Sequence State (.D01 -> .D02 -> .D03 ...)
        self.current_file_path: str = ""
        self.hourly_files: list[str] = []
        self.current_hour_idx: int = 0
        self.current_hour_num: int = 1

        # Default data directory: ./epgData
        self.data_dir = os.path.join(os.getcwd(), "epgData")
        os.makedirs(self.data_dir, exist_ok=True)

        pg.setConfigOptions(antialias=False, useOpenGL=False)
        self._build_ui()
        self._build_menu_and_shortcuts()

    def _build_ui(self):
        main_container = QWidget()
        main_vlayout = QVBoxLayout(main_container)
        main_vlayout.setContentsMargins(6, 6, 6, 6)
        self.setCentralWidget(main_container)

        # Top Control Toolbar
        toolbar_layout = QHBoxLayout()

        open_btn = QPushButton("Open EPG File (epgData/)")
        open_btn.setStyleSheet("font-weight: bold; padding: 5px 10px;")
        open_btn.clicked.connect(self.open_signal_dialog)
        toolbar_layout.addWidget(open_btn)

        # Hourly Navigation Controls (.D01 <-> .D02 <-> .D03)
        self.prev_hour_btn = QPushButton("◀ Prev Hour")
        self.prev_hour_btn.setToolTip("Load previous hour file in sequence (Ctrl+Left)")
        self.prev_hour_btn.setEnabled(False)
        self.prev_hour_btn.clicked.connect(self.load_prev_hour)
        toolbar_layout.addWidget(self.prev_hour_btn)

        self.hour_status_label = QLabel("Hour: --")
        self.hour_status_label.setStyleSheet("font-weight: bold; color: #81D4FA; padding: 0 6px;")
        toolbar_layout.addWidget(self.hour_status_label)

        self.next_hour_btn = QPushButton("Next Hour ▶")
        self.next_hour_btn.setToolTip("Load next hour file in sequence, e.g. .D02 -> .D03 (Ctrl+Right)")
        self.next_hour_btn.setEnabled(False)
        self.next_hour_btn.clicked.connect(self.load_next_hour)
        toolbar_layout.addWidget(self.next_hour_btn)

        self.file_label = QLabel("No file loaded (Ctrl+O)")
        self.file_label.setStyleSheet("color: #B0BEC5; margin-left: 6px;")
        toolbar_layout.addWidget(self.file_label)

        toolbar_layout.addStretch()

        # Bounded Y-Axis Controls (Default -5 mV to 5 mV)
        toolbar_layout.addWidget(QLabel("Y-Min (mV):"))
        self.ymin_spin = QDoubleSpinBox()
        self.ymin_spin.setRange(-100.0, 100.0)
        self.ymin_spin.setValue(-5.0)
        self.ymin_spin.setSingleStep(1.0)
        self.ymin_spin.valueChanged.connect(self._apply_y_bounds)
        toolbar_layout.addWidget(self.ymin_spin)

        toolbar_layout.addWidget(QLabel("Y-Max (mV):"))
        self.ymax_spin = QDoubleSpinBox()
        self.ymax_spin.setRange(-100.0, 100.0)
        self.ymax_spin.setValue(5.0)
        self.ymax_spin.setSingleStep(1.0)
        self.ymax_spin.valueChanged.connect(self._apply_y_bounds)
        toolbar_layout.addWidget(self.ymax_spin)

        # Spectrogram Snapshot Controls
        toolbar_layout.addWidget(QLabel("Spectrogram:"))
        self.spec_mode_combo = QComboBox()
        self.spec_mode_combo.addItem("Current View Window", "view")
        self.spec_mode_combo.addItem("Around Static Click Cursor (±15s)", "static")
        self.spec_mode_combo.addItem("Around Hover Cursor (±15s)", "hover")
        toolbar_layout.addWidget(self.spec_mode_combo)

        self.snap_spec_btn = QPushButton("Take Spectrogram Snapshot [Key: S]")
        self.snap_spec_btn.setStyleSheet(
            "background-color: #FFB300; color: black; font-weight: bold; padding: 5px 12px;"
        )
        self.snap_spec_btn.clicked.connect(self.take_spectrogram_snapshot)
        toolbar_layout.addWidget(self.snap_spec_btn)

        main_vlayout.addLayout(toolbar_layout)

        # Vertical Plot Splitter
        central_splitter = QSplitter(Qt.Orientation.Vertical)
        main_vlayout.addWidget(central_splitter)

        # 1. Top Overview Navigation Plot
        self.overview_widget = pg.PlotWidget(
            title="Full Recording Overview (Drag Blue Box OR Click Anywhere on Bar to Jump Keeping Current Width)"
        )
        self.overview_widget.setMaximumHeight(125)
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
        central_splitter.addWidget(self.overview_widget)

        # 2. Main Signal Trace Plot
        self.main_plot = pg.PlotWidget(
            title="EPG Signal Trace — Click to Place Static Cursor | Press [1-7] to Annotate | Drag Flag Squares to Fine-Tune"
        )
        self.main_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.main_plot.getAxis("left").enableAutoSIPrefix(False)
        self.main_plot.setLabel("left", "Potential (mV)")
        self.main_plot.setLabel("bottom", "Time (s)")
        self.main_plot.showGrid(x=True, y=True, alpha=0.25)

        self.main_plot.setMouseEnabled(x=True, y=False)
        self._apply_y_bounds()

        self.main_curve = self.main_plot.plot(pen=pg.mkPen("#FFFFFF", width=1.1))
        self.main_curve.setDownsampling(auto=True, method="peak")
        self.main_curve.setClipToView(True)

        # Dynamic Hover Cursor (Yellow dashed line)
        self.vline = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("#FFEB3B", width=1, style=Qt.PenStyle.DashLine)
        )
        self.vline.setZValue(5)
        self.vline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.vline.setAcceptHoverEvents(False)
        self.main_plot.addItem(self.vline, ignoreBounds=True)

        # Static Pinned Click Cursor (Solid Cyan line with seconds label near bottom)
        self.static_vline = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#00E5FF", width=2.0, style=Qt.PenStyle.SolidLine),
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

        self.main_plot.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.main_plot.scene().sigMouseClicked.connect(self._on_main_plot_clicked)
        self.main_plot.sigXRangeChanged.connect(self._sync_overview_from_main_plot)
        central_splitter.addWidget(self.main_plot)

        # 3. Bottom Spectrogram Snapshot Plot (STFT)
        self.spec_plot = pg.PlotWidget(
            title="Spectrogram Snapshot (0-25 Hz) — Navigate to any window and press [S] or click 'Take Spectrogram Snapshot'"
        )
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
        central_splitter.addWidget(self.spec_plot)
        central_splitter.setSizes([115, 510, 260])

        # 4. Right Dock: Controls, .ANA Table & AI Workflows
        dock = QDockWidget("Annotation & AI Workflow Control", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        dock_tabs = QTabWidget()
        dock.setWidget(dock_tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        # Tab A: Annotations
        ana_tab = QWidget()
        ana_layout = QVBoxLayout(ana_tab)

        self.cursor_label = QLabel("Static Click: 0.00 s | Hover: 0.00 s [Target: Static]")
        self.cursor_label.setStyleSheet("font-weight: bold; color: #4FC3F7;")
        ana_layout.addWidget(self.cursor_label)

        btn_row = QHBoxLayout()
        for code, spec in WAVEFORM_SPECS.items():
            if code == 99:
                continue
            btn = QPushButton(f"[{spec['key']}] {spec['name']}")
            btn.setStyleSheet(f"background-color: {spec['color']}; color: black; font-weight: bold;")
            btn.clicked.connect(lambda checked, c=code: self.add_annotation_at_active_cursor(c))
            btn_row.addWidget(btn)
        ana_layout.addLayout(btn_row)

        self.ana_table = QTableWidget(0, 4)
        self.ana_table.setHorizontalHeaderLabels(["Code", "Waveform", "Start (s)", "Duration (s)"])
        self.ana_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ana_table.cellDoubleClicked.connect(self._jump_to_annotation_row)
        ana_layout.addWidget(self.ana_table)

        del_btn = QPushButton("Delete Selected Annotation Marker")
        del_btn.clicked.connect(self.delete_selected_annotation)
        ana_layout.addWidget(del_btn)

        io_row = QHBoxLayout()
        load_ana_btn = QPushButton("Load .ANA")
        load_ana_btn.clicked.connect(self.load_ana_dialog)
        save_ana_btn = QPushButton("Save .ANA")
        save_ana_btn.clicked.connect(self.save_ana_dialog)
        io_row.addWidget(load_ana_btn)
        io_row.addWidget(save_ana_btn)
        ana_layout.addLayout(io_row)
        dock_tabs.addTab(ana_tab, ".ANA Annotations")

        # Tab B: AI Model Configuration & Execution
        ai_tab = QWidget()
        ai_layout = QVBoxLayout(ai_tab)

        proj_group = QGroupBox("AI Project & Architecture Configuration")
        form = QFormLayout(proj_group)

        self.arch_combo = QComboBox()
        self.arch_combo.addItem("ContextEPGNet (1D U-Net + Transformer Context)", "context_unet")
        self.arch_combo.addItem("EPGUNet1D (Dense Sample Segmentation)", "unet1d")
        self.arch_combo.addItem("DiscoCNN1D (DiscoEPG 1024-step Window CNN)", "disco_cnn")
        form.addRow("Architecture:", self.arch_combo)

        self.win_spin = QSpinBox()
        self.win_spin.setRange(256, 60000)
        self.win_spin.setSingleStep(256)
        self.win_spin.setValue(1024)
        form.addRow("Window / Token Size:", self.win_spin)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(5)
        self.lr_spin.setValue(0.001)
        form.addRow("Learning Rate:", self.lr_spin)

        ai_layout.addWidget(proj_group)

        gen_proj_btn = QPushButton("Export DiscoEPG Project Config (.json)")
        gen_proj_btn.clicked.connect(self.generate_ai_project_config)
        ai_layout.addWidget(gen_proj_btn)

        run_ai_btn = QPushButton("Run AI Segmentation on Signal")
        run_ai_btn.setStyleSheet("background-color: #66BB6A; color: black; font-weight: bold; padding: 6px;")
        run_ai_btn.clicked.connect(self.trigger_ai_inference)
        ai_layout.addWidget(run_ai_btn)

        self.ai_log = QTextEdit()
        self.ai_log.setReadOnly(True)
        self.ai_log.setPlaceholderText("AI workflow logs will display here...")
        ai_layout.addWidget(self.ai_log)

        dock_tabs.addTab(ai_tab, "AI Workflows")

    def _build_menu_and_shortcuts(self):
        menubar = self.menuBar()

        # File Menu
        file_menu = menubar.addMenu("&File")

        open_act = QAction("Open Raw EPG (epgData/)...", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self.open_signal_dialog)
        file_menu.addAction(open_act)

        prev_hr_act = QAction("Previous Hour Recording (.D0x)", self)
        prev_hr_act.setShortcut(QKeySequence("Ctrl+Left"))
        prev_hr_act.triggered.connect(self.load_prev_hour)
        file_menu.addAction(prev_hr_act)

        next_hr_act = QAction("Next Hour Recording (.D0x)", self)
        next_hr_act.setShortcut(QKeySequence("Ctrl+Right"))
        next_hr_act.triggered.connect(self.load_next_hour)
        file_menu.addAction(next_hr_act)

        file_menu.addSeparator()

        load_ana_act = QAction("Load .ANA File...", self)
        load_ana_act.triggered.connect(self.load_ana_dialog)
        file_menu.addAction(load_ana_act)

        save_act = QAction("Save Annotations (.ANA)...", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self.save_ana_dialog)
        file_menu.addAction(save_act)

        # Options / Settings Menu
        options_menu = menubar.addMenu("&Options")

        fs_act = QAction(f"Set Sampling Rate (Current: {self.fs} Hz)...", self)
        fs_act.triggered.connect(lambda: self.configure_sampling_rate(fs_act))
        options_menu.addAction(fs_act)

        cursor_mode_menu = options_menu.addMenu("Annotation Position Cursor")
        cursor_group = QActionGroup(self)
        cursor_group.setExclusive(True)

        self.act_static_target = QAction("Static Click Cursor (Cyan) [Default]", self, checkable=True)
        self.act_static_target.setChecked(True)
        self.act_static_target.triggered.connect(lambda: self.set_annotation_cursor_mode("static"))
        cursor_group.addAction(self.act_static_target)
        cursor_mode_menu.addAction(self.act_static_target)

        self.act_hover_target = QAction("Dynamic Hover Cursor (Yellow)", self, checkable=True)
        self.act_hover_target.triggered.connect(lambda: self.set_annotation_cursor_mode("hover"))
        cursor_group.addAction(self.act_hover_target)
        cursor_mode_menu.addAction(self.act_hover_target)

        options_menu.addSeparator()

        self.cum_time_act = QAction("Use Cumulative Hour Time Offset (.D02 starts at 3600s)", self)
        self.cum_time_act.setCheckable(True)
        self.cum_time_act.setChecked(self.cumulative_hour_time)
        self.cum_time_act.triggered.connect(self.toggle_cumulative_hour_time)
        options_menu.addAction(self.cum_time_act)

        # Hotkeys 1-7 & 9 for point annotations
        for code, spec in WAVEFORM_SPECS.items():
            shortcut_act = QAction(f"Annotate {spec['name']}", self)
            shortcut_act.setShortcut(QKeySequence(spec["key"]))
            shortcut_act.triggered.connect(lambda checked, c=code: self.add_annotation_at_active_cursor(c))
            self.addAction(shortcut_act)

        # Hotkey 'S' to capture Spectrogram Snapshot
        spec_shortcut = QAction("Take Spectrogram Snapshot", self)
        spec_shortcut.setShortcut(QKeySequence("S"))
        spec_shortcut.triggered.connect(self.take_spectrogram_snapshot)
        self.addAction(spec_shortcut)

    def set_annotation_cursor_mode(self, mode: str):
        self.annotation_cursor_mode = mode
        self._update_cursor_status_label()

    def configure_sampling_rate(self, menu_action: QAction):
        new_fs, ok = QInputDialog.getInt(
            self,
            "Sampling Rate Settings",
            "Enter EPG Recording Sampling Rate (Hz):",
            value=self.fs,
            min=1,
            max=20000,
            step=10
        )
        if ok and new_fs != self.fs:
            self.fs = new_fs
            menu_action.setText(f"Set Sampling Rate (Current: {self.fs} Hz)...")
            if self.current_file_path:
                self.load_specific_file(self.current_file_path)

    def toggle_cumulative_hour_time(self, checked: bool):
        self.cumulative_hour_time = checked
        if self.current_file_path:
            self.load_specific_file(self.current_file_path)

    def _get_flag_y_pos(self) -> float:
        """Returns the Y coordinate near the top of the plot where annotation flags sit."""
        ymin = self.ymin_spin.value()
        ymax = self.ymax_spin.value()
        if ymax <= ymin:
            ymax = ymin + 1.0
        return ymax - 0.06 * (ymax - ymin)

    def _apply_y_bounds(self):
        """Bounds the signal Y-axis to [ymin, ymax] (default -5 to 5 mV) and repositions flags."""
        ymin = self.ymin_spin.value()
        ymax = self.ymax_spin.value()
        if ymax <= ymin:
            ymax = ymin + 1.0
        self.main_plot.setYRange(ymin, ymax, padding=0.02)
        self.overview_widget.setYRange(ymin, ymax, padding=0.05)

        flag_y = self._get_flag_y_pos()
        for flag in self.flag_items:
            flag.setPos(flag.pt.time_sec, flag_y)
            flag._sync_pixel_scale()

    def _update_cursor_status_label(self):
        target_name = "Static Click" if self.annotation_cursor_mode == "static" else "Hover"
        self.cursor_label.setText(
            f"Static Click: {self.static_cursor_time_sec:.2f} s | Hover: {self.cursor_time_sec:.2f} s "
            f"[Annotate At: {target_name}]"
        )

    def _refresh_plots_and_table(self):
        if len(self.time_data) == 0:
            return
        min_t = float(self.time_data[0])
        max_t = float(self.time_data[-1])
        total_span = max(1.0, max_t - min_t)

        self.overview_curve.setData(self.time_data, self.volt_data)
        self.main_curve.setData(self.time_data, self.volt_data)

        self.main_plot.setLimits(
            xMin=min_t,
            xMax=max_t,
            minXRange=1.0,
            maxXRange=total_span
        )

        self.overview_widget.setLimits(xMin=min_t, xMax=max_t, minXRange=total_span, maxXRange=total_span)
        self.overview_widget.setXRange(min_t, max_t, padding=0)
        self.view_region.setBounds([min_t, max_t])

        initial_end = min(min_t + 120.0, max_t)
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

        self._apply_y_bounds()
        self.refresh_annotation_overlays()
        self.take_spectrogram_snapshot()

    def _on_overview_clicked(self, event):
        """Jumps the view window to the clicked point on the overview bar while preserving width."""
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

    def _on_mouse_moved(self, pos):
        if len(self.time_data) == 0:
            return
        if self.main_plot.sceneBoundingRect().contains(pos):
            mouse_point = self.main_plot.plotItem.vb.mapSceneToView(pos)
            min_t = float(self.time_data[0])
            max_t = float(self.time_data[-1])
            self.cursor_time_sec = float(np.clip(mouse_point.x(), min_t, max_t))
            self.vline.setPos(self.cursor_time_sec)
            self._update_cursor_status_label()

    def _on_main_plot_clicked(self, event):
        """
        Places the static cyan cursor where the user left-clicks, ignoring clicks
        that land on a draggable annotation flag or marker line.
        """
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
        for flag in self.flag_items:
            flag._sync_pixel_scale()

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
        for flag in self.flag_items:
            flag._sync_pixel_scale()

    def add_annotation_at_active_cursor(self, code: int):
        """Adds an annotation at the Static Click Cursor (default) or Hover Cursor based on Options."""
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
        self.annotations.sort(key=lambda p: p.time_sec)
        self.refresh_annotation_overlays()

    def on_annotation_marker_dragged(
        self,
        pt: AnnotationPoint,
        marker_line: pg.InfiniteLine,
        flag_item: DraggableAnnotationFlag,
        new_time_sec: float,
        is_finish: bool = False
    ):
        """Real-time handler when an annotation flag square or line is dragged."""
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
        flag_item.setPos(clamped_t, self._get_flag_y_pos())

        self.cursor_label.setText(f"Dragging [{pt.label}] Marker -> {clamped_t:.2f} s ({pt.voltage:.2f} mV)")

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
        if 0 <= row < len(self.annotations):
            del self.annotations[row]
            self.refresh_annotation_overlays()

    def _jump_to_annotation_row(self, row: int, col: int):
        if 0 <= row < len(self.annotations) and len(self.time_data) > 0:
            t_center = self.annotations[row].time_sec
            min_t = float(self.time_data[0])
            max_t = float(self.time_data[-1])
            self.static_cursor_time_sec = float(np.clip(t_center, min_t, max_t))
            self.static_vline.setPos(self.static_cursor_time_sec)
            self.static_vline.label.setText(f"{self.static_cursor_time_sec:.2f} s")
            self._update_cursor_status_label()

            self.main_plot.setXRange(max(min_t, t_center - 15.0), min(max_t, t_center + 45.0), padding=0)
            self.take_spectrogram_snapshot()

    def refresh_annotation_overlays(self):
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
        self.ana_table.setRowCount(len(self.annotations))

        min_t = float(self.time_data[0]) if len(self.time_data) else 0.0
        max_t = float(self.time_data[-1]) if len(self.time_data) else 0.0
        flag_y = self._get_flag_y_pos()

        for i, pt in enumerate(self.annotations):
            next_t = self.annotations[i + 1].time_sec if (i + 1) < len(self.annotations) else max_t
            dur = max(0.0, next_t - pt.time_sec)
            spec = WAVEFORM_SPECS.get(pt.code, {"name": str(pt.code), "color": "#FFFFFF"})

            self.ana_table.setItem(i, 0, QTableWidgetItem(str(pt.code)))
            name_item = QTableWidgetItem(spec["name"])
            name_item.setBackground(QColor(spec["color"]))
            name_item.setForeground(QColor("#000000"))
            self.ana_table.setItem(i, 1, name_item)
            self.ana_table.setItem(i, 2, QTableWidgetItem(f"{pt.time_sec:.2f}"))
            self.ana_table.setItem(i, 3, QTableWidgetItem(f"{dur:.2f}"))

            if pt.code != 99:
                c = QColor(spec["color"])
                c.setAlpha(40)
                reg = pg.LinearRegionItem([pt.time_sec, max(pt.time_sec, next_t)], brush=pg.mkBrush(c), movable=False)
                reg.setZValue(-10)
                self.main_plot.addItem(reg)
                self._pt_to_region_idx[id(pt)] = len(self.region_items)
                self.region_items.append(reg)

                line = pg.InfiniteLine(
                    pos=pt.time_sec,
                    angle=90,
                    movable=True,
                    bounds=[min_t, max_t],
                    pen=pg.mkPen(spec["color"], width=1.8),
                    hoverPen=pg.mkPen("#FFFFFF", width=2.5)
                )
                line.setZValue(20)
                self.main_plot.addItem(line)

                flag = DraggableAnnotationFlag(pt, line, self)
                flag.setPos(pt.time_sec, flag_y)
                self.main_plot.addItem(flag)
                flag._sync_pixel_scale()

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

    def take_spectrogram_snapshot(self):
        """
        Computes a clean, overflow-safe float64 STFT spectrogram snapshot of the selected window
        that scales smoothly whether viewing 5 seconds or the full 3600-second hour.
        """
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
            segment,
            fs=self.fs,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            scaling="density"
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
            f"Spectrogram Snapshot: {t_start:.2f} s to {t_end:.2f} s (Duration: {t_end - t_start:.2f} s)"
        )

    def load_specific_file(self, path: str):
        """Loads a specific EPG file and updates hourly sequence navigation buttons."""
        try:
            self.current_file_path = path
            self.hourly_files, self.current_hour_idx, self.current_hour_num = (
                EPGFileHandler.get_hourly_sequence(path)
            )
            self.time_offset_sec = (
                (self.current_hour_num - 1) * 3600.0 if self.cumulative_hour_time else 0.0
            )

            self.time_data, self.volt_data = EPGFileHandler.load_signal(
                path, fs=self.fs, time_offset_sec=self.time_offset_sec
            )

            total_hrs = len(self.hourly_files)
            self.prev_hour_btn.setEnabled(self.current_hour_idx > 0)
            self.next_hour_btn.setEnabled(self.current_hour_idx + 1 < total_hrs)
            ext_str = os.path.splitext(path)[1]
            self.hour_status_label.setText(
                f"Hour {self.current_hour_idx + 1}/{total_hrs} ({ext_str})"
            )

            self.file_label.setText(
                f"{os.path.basename(path)} ({len(self.volt_data)} samples, "
                f"{self.time_data[0]:.0f}s–{self.time_data[-1]:.1f}s @ {self.fs}Hz)"
            )

            base_no_ext = os.path.splitext(path)[0]
            ana_candidates = [base_no_ext + ".ANA", base_no_ext + ".ana"]
            loaded_ana = False
            for cand in ana_candidates:
                if os.path.exists(cand):
                    self.annotations = EPGFileHandler.load_ana(cand)
                    loaded_ana = True
                    break

            if not loaded_ana:
                self.annotations = [
                    AnnotationPoint(1, float(self.time_data[0]), float(self.volt_data[0])),
                    AnnotationPoint(99, float(self.time_data[-1]), 0.0)
                ]

            self._refresh_plots_and_table()
        except Exception as exc:
            QMessageBox.critical(self, "Error Loading File", f"Could not load {path}:\n{exc}")

    def load_prev_hour(self):
        if self.current_hour_idx > 0:
            self.load_specific_file(self.hourly_files[self.current_hour_idx - 1])

    def load_next_hour(self):
        if self.current_hour_idx + 1 < len(self.hourly_files):
            self.load_specific_file(self.hourly_files[self.current_hour_idx + 1])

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
            self.annotations = EPGFileHandler.load_ana(path)
            self.refresh_annotation_overlays()

    def save_ana_dialog(self):
        default_name = (
            os.path.splitext(self.current_file_path)[0] + ".ANA"
            if self.current_file_path else os.path.join(self.data_dir, "recording.ANA")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Stylet+ .ANA File", default_name, "ANA Files (*.ANA *.ana)"
        )
        if path:
            end_t = float(self.time_data[-1]) if len(self.time_data) else 0.0
            EPGFileHandler.save_ana(path, self.annotations, end_t)
            QMessageBox.information(self, "Saved", f"Saved {len(self.annotations)} markers to:\n{path}")

    def generate_ai_project_config(self):
        arch = self.arch_combo.currentData()
        config = {
            "project_name": "EPG_AI_Segmentation_Workflow",
            "data_directory": self.data_dir,
            "compatible_packages": ["DiscoEPG", "EPG-Studio-PyTorch"],
            "data_settings": {
                "sampling_rate_hz": self.fs,
                "window_length": self.win_spin.value(),
                "waveform_classes": ["NP", "C", "pd", "E1", "E2", "F", "G"],
                "ana_code_mapping": {str(k): v["name"] for k, v in WAVEFORM_SPECS.items()}
            },
            "model_settings": {
                "architecture": arch,
                "learning_rate": self.lr_spin.value(),
                "batch_size": 64 if arch == "disco_cnn" else 8,
                "use_context_transition_constraint": arch == "context_unet"
            }
        }
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save AI Workflow Config", os.path.join(self.data_dir, "epg_workflow_config.json"), "JSON (*.json)"
        )
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            self.ai_log.append(f"[Workflow Saved] Wrote config to {out_path}")

    def trigger_ai_inference(self):
        if len(self.volt_data) == 0:
            QMessageBox.warning(self, "No Signal", "Please open an EPG signal file first.")
            return
        arch = self.arch_combo.currentData()
        self.ai_log.append(f"[AI Engine] Running {arch} segmentation on {len(self.volt_data)} samples...")
        self.worker = AIWorkerThread(
            arch=arch, voltage=self.volt_data, fs=self.fs, time_offset_sec=self.time_offset_sec
        )
        self.worker.finished_inference.connect(self._on_ai_inference_complete)
        self.worker.start()

    def _on_ai_inference_complete(self, predicted_points: list, arch: str):
        self.annotations = predicted_points
        self.refresh_annotation_overlays()
        self.ai_log.append(
            f"[AI Complete] {arch} generated {len(predicted_points)} .ANA state transitions."
        )


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = EPGAnnotationSuite()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()