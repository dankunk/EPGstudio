import sys
import os
import json
from typing import Optional, List, Dict, Tuple, Any

import numpy as np
from scipy import signal as sp_signal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem, QDockWidget,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
    QMessageBox, QHeaderView, QTabWidget, QTextEdit, QSplitter, QInputDialog,
    QLineEdit, QProgressBar, QCheckBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QRectF
from PyQt6.QtGui import (
    QColor, QAction, QActionGroup, QKeySequence, QPainter, QPen, QBrush,
    QFont, QTransform, QPainterPath
)
import pyqtgraph as pg

from .epg_io import EPGFileHandler, AnnotationPoint, WAVEFORM_SPECS, END_CODES
from .models import build_model, load_trained_checkpoint, run_sliding_inference
from .trainer import discover_paired_recordings, TrainingWorkerThread


class DraggableAnnotationFlag(pg.GraphicsObject):
    """
    A small square waveform flag ('NP', 'C', 'pd', etc.) rendered flush to the LEFT
    of an annotation marker line.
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

        lookup_code = 8 if pt.code == 3 else (12 if pt.code in END_CODES else pt.code)
        spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(pt.code), "color": "#FFFFFF"})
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
        self.flag_rect = QRectF(-32.0, -12.0, 32.0, 24.0)
        self._sync_pixel_scale()

    def _sync_pixel_scale(self):
        vb = self.suite.main_plot.plotItem.vb
        if vb is None:
            return
        dx_px, dy_px = vb.viewPixelSize()
        if dx_px > 0 and dy_px > 0:
            self.setTransform(QTransform.fromScale(float(dx_px), -float(dy_px)))

    def viewTransformChanged(self):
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


class InferenceWorkerThread(QThread):
    finished_inference = pyqtSignal(list, str)
    failed_inference = pyqtSignal(str)

    def __init__(
        self,
        voltage: np.ndarray,
        fs: int = 100,
        time_offset_sec: float = 0.0,
        ckpt_path: Optional[str] = None,
        fallback_arch: str = "context_unet",
        min_duration_sec: float = 1.0,
        use_viterbi_grammar: bool = True
    ):
        super().__init__()
        self.voltage = voltage
        self.fs = fs
        self.time_offset_sec = time_offset_sec
        self.ckpt_path = ckpt_path
        self.fallback_arch = fallback_arch
        self.min_duration_sec = min_duration_sec
        self.use_viterbi_grammar = use_viterbi_grammar

    def run(self):
        try:
            if self.ckpt_path and os.path.isfile(self.ckpt_path):
                model, payload = load_trained_checkpoint(self.ckpt_path)
                cfg = payload.get("config", {})
                arch = payload.get("arch", cfg.get("architecture", self.fallback_arch))
                win_samples = int(cfg.get("window_samples", 4096))
                best_ep = payload.get("best_epoch", payload.get("epoch", "?"))
                v_loss = payload.get("val_loss", 0.0)
                grammar_tag = "+ViterbiGrammar" if self.use_viterbi_grammar else "+RawArgmax"
                model_label = (
                    f"{os.path.basename(os.path.dirname(self.ckpt_path))} "
                    f"[best_model.pt @ Ep {best_ep}, ValLoss={v_loss:.3f} {grammar_tag}]"
                )
            else:
                arch = self.fallback_arch
                model = build_model(arch, num_classes=7)
                win_samples = 4096
                model_label = f"Untrained {arch}"

            dense_preds = run_sliding_inference(
                model,
                self.voltage,
                arch=arch,
                fs=self.fs,
                window_samples=win_samples,
                use_viterbi_grammar=self.use_viterbi_grammar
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
        self.setWindowTitle("EPG-Studio: SLEAP-Style Annotation, Training & Inference Suite")
        self.resize(1600, 940)

        self.fs: int = 100
        self.stitch_all_hours: bool = True
        self.time_offset_sec: float = 0.0
        self.annotation_cursor_mode: str = "static"

        self.time_data = np.array([], dtype=np.float32)
        self.volt_data = np.array([], dtype=np.float32)
        self.annotations: list[AnnotationPoint] = []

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

        # Training curve history for live Torch plot
        self.batch_steps_x: list[float] = []
        self.batch_loss_y: list[float] = []
        self.train_epochs_x: list[int] = []
        self.train_loss_y: list[float] = []
        self.val_loss_y: list[float] = []
        self.val_f1_y: list[float] = []
        self.train_worker: Optional[TrainingWorkerThread] = None

        pg.setConfigOptions(antialias=False, useOpenGL=False)
        self._build_ui()
        self._build_menu_and_shortcuts()
        self.refresh_dataset_summary()
        self.refresh_trained_models_list()

    def _build_ui(self):
        main_container = QWidget()
        main_vlayout = QVBoxLayout(main_container)
        main_vlayout.setContentsMargins(6, 6, 6, 6)
        self.setCentralWidget(main_container)

        toolbar_layout = QHBoxLayout()

        open_btn = QPushButton("Open EPG File (epgData/)")
        open_btn.setStyleSheet("font-weight: bold; padding: 5px 10px;")
        open_btn.clicked.connect(self.open_signal_dialog)
        toolbar_layout.addWidget(open_btn)

        self.prev_hour_btn = QPushButton("◀ Prev Hour")
        self.prev_hour_btn.setToolTip("Jump to previous hour block (Ctrl+Left)")
        self.prev_hour_btn.setEnabled(False)
        self.prev_hour_btn.clicked.connect(self.load_prev_hour)
        toolbar_layout.addWidget(self.prev_hour_btn)

        self.hour_status_label = QLabel("Hour: --")
        self.hour_status_label.setStyleSheet("font-weight: bold; color: #81D4FA; padding: 0 6px;")
        toolbar_layout.addWidget(self.hour_status_label)

        self.next_hour_btn = QPushButton("Next Hour ▶")
        self.next_hour_btn.setToolTip("Jump to next hour block (Ctrl+Right)")
        self.next_hour_btn.setEnabled(False)
        self.next_hour_btn.clicked.connect(self.load_next_hour)
        toolbar_layout.addWidget(self.next_hour_btn)

        self.file_label = QLabel("No file loaded (Ctrl+O)")
        self.file_label.setStyleSheet("color: #B0BEC5; margin-left: 6px;")
        toolbar_layout.addWidget(self.file_label)

        toolbar_layout.addStretch()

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
            title="EPG Signal Trace — Click to Place Static Cursor | Keys [1,2,4,5,6,7,8] Annotate | Drag Flag Squares"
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

        # 4. Right Dock: SLEAP-Style 3-Pillar Workflow
        dock = QDockWidget("SLEAP-Style EPG Workflow: Annotate • Train • Inference", self)
        dock.setMinimumWidth(470)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        self.dock_tabs = QTabWidget()
        dock.setWidget(self.dock_tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        self._build_annotate_tab()
        self._build_train_tab()
        self._build_inference_tab()

    def _build_annotate_tab(self):
        ana_tab = QWidget()
        ana_layout = QVBoxLayout(ana_tab)

        self.cursor_label = QLabel("Static Click: 0.00 s | Hover: 0.00 s [Target: Static]")
        self.cursor_label.setStyleSheet("font-weight: bold; color: #4FC3F7;")
        ana_layout.addWidget(self.cursor_label)

        btn_row = QHBoxLayout()
        for code, spec in WAVEFORM_SPECS.items():
            if code in END_CODES:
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
        save_ana_btn = QPushButton("Save .ANA (Ctrl+S)")
        save_ana_btn.setStyleSheet("font-weight: bold;")
        save_ana_btn.clicked.connect(self.save_ana_dialog)
        io_row.addWidget(load_ana_btn)
        io_row.addWidget(save_ana_btn)
        ana_layout.addLayout(io_row)

        self.dock_tabs.addTab(ana_tab, "1. Annotate (.ANA)")

    def _build_train_tab(self):
        train_tab = QWidget()
        layout = QVBoxLayout(train_tab)

        dir_group = QGroupBox("1. Dataset & Model Run Directories")
        dir_form = QFormLayout(dir_group)

        data_row = QHBoxLayout()
        self.train_data_edit = QLineEdit(self.data_dir)
        data_browse_btn = QPushButton("Browse...")
        data_browse_btn.clicked.connect(self.browse_training_data_dir)
        data_row.addWidget(self.train_data_edit)
        data_row.addWidget(data_browse_btn)
        dir_form.addRow("Data Folder:", data_row)

        self.dataset_summary_lbl = QLabel("Scanning epgData/ for paired .D0x + .ANA files...")
        self.dataset_summary_lbl.setStyleSheet("color: #81C784; font-weight: bold;")
        self.dataset_summary_lbl.setWordWrap(True)
        dir_form.addRow("Discovered:", self.dataset_summary_lbl)

        models_row = QHBoxLayout()
        self.models_dir_edit = QLineEdit(self.models_dir)
        models_browse_btn = QPushButton("Browse...")
        models_browse_btn.clicked.connect(self.browse_models_output_dir)
        models_row.addWidget(self.models_dir_edit)
        models_row.addWidget(models_browse_btn)
        dir_form.addRow("Models Dir:", models_row)

        self.model_name_edit = QLineEdit("r_padi_run1")
        self.model_name_edit.setPlaceholderText("e.g. r_padi_wheat_v1")
        dir_form.addRow("Model Run Name:", self.model_name_edit)

        layout.addWidget(dir_group)

        hp_group = QGroupBox("2. Architecture, Early Stopping & Biological Grammar")
        hp_form = QFormLayout(hp_group)

        self.train_arch_combo = QComboBox()
        self.train_arch_combo.addItem("ContextEPGNet (1D U-Net + Transformer Context)", "context_unet")
        self.train_arch_combo.addItem("EPGUNet1D (Dense Sample Segmentation)", "unet1d")
        self.train_arch_combo.addItem("DiscoCNN1D (DiscoEPG 1024-sample Window Classifier)", "disco_cnn")
        hp_form.addRow("Model Type:", self.train_arch_combo)

        split_win_row = QHBoxLayout()
        self.val_split_spin = QDoubleSpinBox()
        self.val_split_spin.setRange(0.05, 0.50)
        self.val_split_spin.setSingleStep(0.05)
        self.val_split_spin.setDecimals(2)
        self.val_split_spin.setValue(0.20)
        self.win_spin = QSpinBox()
        self.win_spin.setRange(512, 60000)
        self.win_spin.setSingleStep(512)
        self.win_spin.setValue(4096)
        split_win_row.addWidget(QLabel("Val Split:"))
        split_win_row.addWidget(self.val_split_spin)
        split_win_row.addWidget(QLabel("Window:"))
        split_win_row.addWidget(self.win_spin)
        hp_form.addRow("Partitions:", split_win_row)

        ep_batch_row = QHBoxLayout()
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(30)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(0, 100)
        self.patience_spin.setValue(6)
        self.patience_spin.setToolTip(
            "Stop early if validation loss plateaus for X epochs and keep best_model.pt before plateau (0 = disable)"
        )
        ep_batch_row.addWidget(QLabel("Max Epochs:"))
        ep_batch_row.addWidget(self.epochs_spin)
        ep_batch_row.addWidget(QLabel("Plateau Patience:"))
        ep_batch_row.addWidget(self.patience_spin)
        hp_form.addRow("Early Stop:", ep_batch_row)

        lr_batch_row = QHBoxLayout()
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(5)
        self.lr_spin.setRange(0.00001, 0.1)
        self.lr_spin.setSingleStep(0.0005)
        self.lr_spin.setValue(0.001)
        lr_batch_row.addWidget(QLabel("Batch Size:"))
        lr_batch_row.addWidget(self.batch_spin)
        lr_batch_row.addWidget(QLabel("LR:"))
        lr_batch_row.addWidget(self.lr_spin)
        hp_form.addRow("Optimizer:", lr_batch_row)

        self.grammar_loss_chk = QCheckBox("Enforce Canonical EPG Grammar Loss (C→pd→C, E1→E2)")
        self.grammar_loss_chk.setChecked(True)
        self.grammar_loss_chk.setToolTip(
            "Penalizes biologically impossible state transitions during training backpropagation"
        )
        hp_form.addRow(self.grammar_loss_chk)

        layout.addWidget(hp_group)

        ctrl_row = QHBoxLayout()
        self.start_train_btn = QPushButton("▶ Start PyTorch Training Session")
        self.start_train_btn.setStyleSheet(
            "background-color: #4CAF50; color: black; font-weight: bold; padding: 7px;"
        )
        self.start_train_btn.clicked.connect(self.start_training_session)
        ctrl_row.addWidget(self.start_train_btn)

        self.stop_train_btn = QPushButton("■ Stop Early")
        self.stop_train_btn.setStyleSheet("background-color: #EF5350; color: black; font-weight: bold; padding: 7px;")
        self.stop_train_btn.setEnabled(False)
        self.stop_train_btn.clicked.connect(self.stop_training_session)
        ctrl_row.addWidget(self.stop_train_btn)
        layout.addLayout(ctrl_row)

        self.train_progress = QProgressBar()
        self.train_progress.setValue(0)
        layout.addWidget(self.train_progress)

        self.train_status_lbl = QLabel("Ready to train.")
        self.train_status_lbl.setStyleSheet("color: #B0BEC5;")
        self.train_status_lbl.setWordWrap(True)
        layout.addWidget(self.train_status_lbl)

        # Live PyQtGraph Torch Loss Monitor with Best Checkpoint Star Marker
        self.loss_plot = pg.PlotWidget(title="Live PyTorch Training Monitor (★ Marks Best Checkpoint Before Plateau)")
        self.loss_plot.setMinimumHeight(200)
        self.loss_plot.setLabel("bottom", "Epoch")
        self.loss_plot.setLabel("left", "Loss / F1 Score")
        self.loss_plot.showGrid(x=True, y=True, alpha=0.3)
        self.loss_plot.addLegend(offset=(10, 10))

        self.batch_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen(QColor(41, 182, 246, 130), width=1.2), name="Live Batch Loss"
        )
        self.train_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#29B6F6", width=2.2), symbol="o", symbolSize=6, symbolBrush="#29B6F6", name="Train Loss"
        )
        self.val_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#FFA726", width=2.2), symbol="s", symbolSize=6, symbolBrush="#FFA726", name="Val Loss"
        )
        self.val_f1_curve = self.loss_plot.plot(
            pen=pg.mkPen("#66BB6A", width=2, style=Qt.PenStyle.DashLine),
            symbol="t", symbolSize=6, symbolBrush="#66BB6A", name="Val Macro F1"
        )
        self.best_ckpt_marker = self.loss_plot.plot(
            pen=None, symbol="star", symbolSize=14, symbolBrush="#FFEB3B", symbolPen="#000000", name="Best Checkpoint"
        )
        layout.addWidget(self.loss_plot)

        self.dock_tabs.addTab(train_tab, "2. Train Model")

    def _build_inference_tab(self):
        inf_tab = QWidget()
        layout = QVBoxLayout(inf_tab)

        sel_group = QGroupBox("Select Trained Best Checkpoint (best_model.pt from models/)")
        sel_layout = QVBoxLayout(sel_group)

        combo_row = QHBoxLayout()
        self.trained_model_combo = QComboBox()
        self.trained_model_combo.currentIndexChanged.connect(self._on_selected_model_changed)
        combo_row.addWidget(self.trained_model_combo, stretch=1)

        refresh_btn = QPushButton("↻ Refresh")
        refresh_btn.clicked.connect(self.refresh_trained_models_list)
        combo_row.addWidget(refresh_btn)
        sel_layout.addLayout(combo_row)

        self.model_info_lbl = QLabel("No trained models found in models/ yet.")
        self.model_info_lbl.setWordWrap(True)
        self.model_info_lbl.setStyleSheet("color: #81D4FA; font-size: 11px;")
        sel_layout.addWidget(self.model_info_lbl)

        self.viterbi_grammar_chk = QCheckBox(
            "Apply Canonical EPG Viterbi Grammar Decoder (Enforce NP→C, C→pd→C, E1→E2)"
        )
        self.viterbi_grammar_chk.setChecked(True)
        self.viterbi_grammar_chk.setStyleSheet("font-weight: bold; color: #AED581;")
        sel_layout.addWidget(self.viterbi_grammar_chk)

        min_dur_row = QHBoxLayout()
        min_dur_row.addWidget(QLabel("Min Bout Duration Filter (s):"))
        self.min_bout_spin = QDoubleSpinBox()
        self.min_bout_spin.setRange(0.1, 30.0)
        self.min_bout_spin.setSingleStep(0.5)
        self.min_bout_spin.setValue(1.0)
        min_dur_row.addWidget(self.min_bout_spin)
        sel_layout.addLayout(min_dur_row)

        layout.addWidget(sel_group)

        run_curr_btn = QPushButton("▶ Run Best Checkpoint Inference on Current Signal")
        run_curr_btn.setStyleSheet(
            "background-color: #29B6F6; color: black; font-weight: bold; padding: 8px;"
        )
        run_curr_btn.clicked.connect(self.trigger_ai_inference_on_current)
        layout.addWidget(run_curr_btn)

        batch_btn = QPushButton("⚡ Batch Predict Folder of EPG Files -> Save .ANA Files...")
        batch_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        batch_btn.clicked.connect(self.run_batch_folder_inference)
        layout.addWidget(batch_btn)

        self.ai_log = QTextEdit()
        self.ai_log.setReadOnly(True)
        self.ai_log.setPlaceholderText("Training & Inference logs will appear here...")
        layout.addWidget(self.ai_log)

        self.dock_tabs.addTab(inf_tab, "3. Inference")

    def _build_menu_and_shortcuts(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        open_act = QAction("Open Raw EPG (epgData/)...", self)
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

        load_ana_act = QAction("Load .ANA File...", self)
        load_ana_act.triggered.connect(self.load_ana_dialog)
        file_menu.addAction(load_ana_act)

        save_act = QAction("Save Annotations (.ANA)...", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self.save_ana_dialog)
        file_menu.addAction(save_act)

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

        self.stitch_act = QAction("Stitch All Hourly Files (.D01–.D08) Into Continuous Multi-Hour Trace", self)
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

    # --- Training & SLEAP-Style Directory Management ---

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
            self.dataset_summary_lbl.setText("0 paired recordings found (Need matching .D01/.csv + valid .ANA)")
            self.dataset_summary_lbl.setStyleSheet("color: #FFB74D; font-weight: bold;")
        else:
            total_pts = sum(p.num_transitions for p in paired)
            names_preview = ", ".join(p.base_name for p in paired[:3])
            if len(paired) > 3:
                names_preview += ", ..."
            self.dataset_summary_lbl.setText(
                f"{len(paired)} paired recording(s) ({total_pts:,} total .ANA markers) [{names_preview}]"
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
        self.train_status_lbl.setText("Stitching multi-hour recordings & building windows...")

        self.train_worker = TrainingWorkerThread(
            data_dir=data_folder,
            models_root_dir=models_folder,
            run_name=run_name,
            arch=arch,
            fs=self.fs,
            window_samples=self.win_spin.value(),
            val_split=self.val_split_spin.value(),
            epochs=self.epochs_spin.value(),
            batch_size=self.batch_spin.value(),
            lr=self.lr_spin.value(),
            patience=self.patience_spin.value(),
            use_grammar_loss=self.grammar_loss_chk.isChecked()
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
            f"Ep {epoch}: Train={tr_loss:.4f} | Val={val_loss:.4f} | Val F1={val_f1:.3f} "
            f"[★ Best Checkpoint: Ep {best_ep} ({best_val_loss:.4f})]"
        )

    def _on_training_finished(self, run_dir: str, best_val_loss: float, best_epoch: int, stopped_early: bool):
        self.start_train_btn.setEnabled(True)
        self.stop_train_btn.setEnabled(False)
        self.train_progress.setValue(100)
        stop_tag = f"Early Stopped on Plateau -> Kept Epoch {best_epoch}" if stopped_early else f"Best Epoch {best_epoch}"
        self.train_status_lbl.setText(
            f"Done! {stop_tag} (Best Val Loss: {best_val_loss:.4f}) in {os.path.basename(run_dir)}"
        )
        self.ai_log.append(
            f"[Training Complete] {stop_tag}\nSaved best_model.pt (Val Loss: {best_val_loss:.4f}) to:\n{run_dir}\n"
        )
        self.refresh_trained_models_list()

    def _on_training_failed(self, err_msg: str):
        self.start_train_btn.setEnabled(True)
        self.stop_train_btn.setEnabled(False)
        self.train_status_lbl.setText("Training failed.")
        QMessageBox.critical(self, "Training Error", f"Training failed:\n{err_msg}")

    # --- Trained Model Discovery & Inference ---

    def refresh_trained_models_list(self):
        self.trained_model_combo.clear()
        models_root = self.models_dir_edit.text().strip()
        if not os.path.isdir(models_root):
            return

        subdirs = sorted(
            [os.path.join(models_root, d) for d in os.listdir(models_root) if os.path.isdir(os.path.join(models_root, d))],
            reverse=True
        )
        for run_dir in subdirs:
            best_pt = os.path.join(run_dir, "best_model.pt")
            if os.path.isfile(best_pt):
                self.trained_model_combo.addItem(os.path.basename(run_dir), best_pt)

        if self.trained_model_combo.count() == 0:
            self.model_info_lbl.setText(
                "No trained models found in models/ yet. Train a model in Tab 2 (or run untrained fallback)."
            )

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
                best_vloss = cfg.get("best_val_loss", "?")
                best_vf1 = cfg.get("best_val_macro_f1", "?")
                self.model_info_lbl.setText(
                    f"Checkpoint: best_model.pt (Epoch {best_ep} | Val Loss: {best_vloss} | Val F1: {best_vf1})\n"
                    f"Arch: {cfg.get('architecture')} | Window: {cfg.get('window_samples')} | "
                    f"Recordings: {cfg.get('num_paired_recordings')}"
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
        self.ai_log.append(
            f"[Inference] Running best_model.pt (Viterbi Grammar={use_viterbi}) on current signal..."
        )

        self.inf_worker = InferenceWorkerThread(
            voltage=self.volt_data,
            fs=self.fs,
            time_offset_sec=self.time_offset_sec,
            ckpt_path=ckpt_path,
            fallback_arch=fallback_arch,
            min_duration_sec=self.min_bout_spin.value(),
            use_viterbi_grammar=use_viterbi
        )
        self.inf_worker.finished_inference.connect(self._on_ai_inference_complete)
        self.inf_worker.failed_inference.connect(lambda e: QMessageBox.critical(self, "Inference Error", e))
        self.inf_worker.start()

    def _on_ai_inference_complete(self, predicted_points: list, model_label: str):
        self.annotations = predicted_points
        self.refresh_annotation_overlays()
        self.ai_log.append(
            f"[Inference Complete] {model_label} predicted {len(predicted_points)} .ANA transitions."
        )

    def run_batch_folder_inference(self):
        ckpt_path = self.trained_model_combo.currentData()
        if not ckpt_path or not os.path.isfile(ckpt_path):
            QMessageBox.warning(self, "No Trained Model", "Please train and select a model in 'models/' first.")
            return

        target_dir = QFileDialog.getExistingDirectory(self, "Select Folder of EPG Recordings for Batch Prediction", self.data_dir)
        if not target_dir:
            return

        try:
            model, payload = load_trained_checkpoint(ckpt_path)
            cfg = payload.get("config", {})
            arch = payload.get("arch", cfg.get("architecture", "context_unet"))
            win_samples = int(cfg.get("window_samples", 4096))
            use_viterbi = self.viterbi_grammar_chk.isChecked()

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
                    model, v_arr, arch=arch, fs=self.fs, window_samples=win_samples, use_viterbi_grammar=use_viterbi
                )
                pts = EPGFileHandler.dense_labels_to_points(
                    dense, v_arr, fs=self.fs, min_duration_sec=self.min_bout_spin.value()
                )
                out_ana = os.path.splitext(fpath)[0] + "_pred.ANA"
                EPGFileHandler.save_ana(out_ana, pts, float(t_arr[-1]))
                self.ai_log.append(f"[Batch Saved] {os.path.basename(out_ana)} ({len(pts)} transitions)")
                count += 1

            QMessageBox.information(self, "Batch Inference Complete", f"Generated {count} '_pred.ANA' files in:\n{target_dir}")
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

    def _get_flag_y_pos(self) -> float:
        ymin = self.ymin_spin.value()
        ymax = self.ymax_spin.value()
        if ymax <= ymin:
            ymax = ymin + 1.0
        return ymax - 0.06 * (ymax - ymin)

    def _apply_y_bounds(self):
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

        self._apply_y_bounds()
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

        if self.stitch_all_hours and len(self.hourly_files) > 1:
            center_hr = int(np.clip(((rmin + rmax) * 0.5) // 3600.0, 0, len(self.hourly_files) - 1))
            self.current_hour_idx = center_hr
            self.prev_hour_btn.setEnabled(self.current_hour_idx > 0)
            self.next_hour_btn.setEnabled(self.current_hour_idx + 1 < len(self.hourly_files))
            ext_str = os.path.splitext(self.hourly_files[self.current_hour_idx])[1]
            self.hour_status_label.setText(f"Hour {self.current_hour_idx + 1}/{len(self.hourly_files)} ({ext_str})")

        for flag in self.flag_items:
            flag._sync_pixel_scale()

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
        max_t = float(self.time_data[-1]) if len(self.time_data) else 28800.0
        flag_y = self._get_flag_y_pos()

        for i, pt in enumerate(self.annotations):
            next_t = self.annotations[i + 1].time_sec if (i + 1) < len(self.annotations) else max_t
            dur = max(0.0, next_t - pt.time_sec)
            lookup_code = 8 if pt.code == 3 else (12 if pt.code in END_CODES else pt.code)
            spec = WAVEFORM_SPECS.get(lookup_code, {"name": str(pt.code), "color": "#FFFFFF"})

            self.ana_table.setItem(i, 0, QTableWidgetItem(str(pt.code)))
            name_item = QTableWidgetItem(spec["name"])
            name_item.setBackground(QColor(spec["color"]))
            name_item.setForeground(QColor("#000000"))
            self.ana_table.setItem(i, 1, name_item)
            self.ana_table.setItem(i, 2, QTableWidgetItem(f"{pt.time_sec:.2f}"))
            self.ana_table.setItem(i, 3, QTableWidgetItem(f"{dur:.2f}"))

            if pt.code not in END_CODES and len(self.time_data) > 0 and min_t <= pt.time_sec <= max_t:
                c = QColor(spec["color"])
                c.setAlpha(40)
                reg_end = min(max_t, max(pt.time_sec, next_t))
                reg = pg.LinearRegionItem([pt.time_sec, reg_end], brush=pg.mkBrush(c), movable=False)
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
            f"Spectrogram Snapshot: {t_start:.2f} s to {t_end:.2f} s (Duration: {t_end - t_start:.2f} s)"
        )

    def load_specific_file(self, path: str):
        try:
            self.current_file_path = path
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

            self.file_label.setText(
                f"{os.path.basename(base_no_ext)} ({len(self.volt_data):,} samples, "
                f"{self.time_data[0]:.0f}s–{self.time_data[-1]:.0f}s | {len(self.annotations)} .ANA markers)"
            )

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
            self.file_label.setText(
                f"Loaded .ANA: {os.path.basename(path)} ({len(pts)} transitions up to {pts[-1].time_sec:.1f}s)"
            )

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
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = EPGAnnotationSuite()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()