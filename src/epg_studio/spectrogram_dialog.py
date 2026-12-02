"""Popup Spectral Power (Frequency vs Power) inspector window (Ctrl+T)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
)
from scipy import signal as sp_signal

from . import theme
from .ui_controllers import SPEC_MAX_SEC
from .workers import TaskWorker


class SpectrogramPowerDialog(QDialog):
    """Compact non-modal popup showing the spectral power line graph
    (Frequency in Hz on the X-axis, Power in dB on the Y-axis), with an
    optional collapsible 2D spectrogram directly below it."""

    def __init__(self, main_win):
        super().__init__(main_win)
        self.main = main_win
        self.setWindowTitle("Spectral Power")
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.resize(580, 340)
        self.setMinimumSize(400, 260)

        self._gen = 0
        self._worker: Optional[TaskWorker] = None
        self._last_data: Optional[dict] = None
        self._timer = QTimer(self, singleShot=True, interval=180, timeout=self.refresh)

        self._build_ui()
        self.apply_theme()
        QShortcut(QKeySequence("Ctrl+T"), self, activated=self.hide)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # ---- Top compact controls
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("Max freq"))
        self.freq_combo = QComboBox()
        for val, label in [(15.0, "15 Hz"), (25.0, "25 Hz"), (50.0, "50 Hz"), (0.0, "Nyquist")]:
            self.freq_combo.addItem(label, val)
        self.freq_combo.setCurrentIndex(1)  # 25 Hz default
        self.freq_combo.currentIndexChanged.connect(self.schedule_refresh)
        ctrl.addWidget(self.freq_combo)

        self.chk_show_spec = QCheckBox("Spectrogram")
        self.chk_show_spec.setChecked(False)
        self.chk_show_spec.setToolTip("Show the 2D time-frequency spectrogram below the spectral power line")
        self.chk_show_spec.toggled.connect(self._toggle_spectrogram)
        ctrl.addWidget(self.chk_show_spec)

        self.chk_follow = QCheckBox("Follow view")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip("Automatically update when the main trace scrolls or zooms")
        self.chk_follow.toggled.connect(lambda on: self.schedule_refresh() if on else None)
        ctrl.addWidget(self.chk_follow)

        ctrl.addStretch(1)
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh)
        ctrl.addWidget(self.btn_refresh)
        root.addLayout(ctrl)

        # ---- Vertical splitter: Power Spectrum line plot (top) + optional Spectrogram (bottom)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        root.addWidget(self.splitter, 1)

        # 1) Main plot: Spectral Power (dB) vs Frequency (Hz on X-axis)
        self.psd_plot = pg.PlotWidget()
        self.psd_plot.setLabel("bottom", "Frequency (Hz)")
        self.psd_plot.setLabel("left", "Spectral Power (dB)")
        self.psd_plot.getPlotItem().getAxis("left").setWidth(52)
        self.psd_plot.setMouseEnabled(x=False, y=False)
        self.psd_mean_curve = self.psd_plot.plot(name="Window mean")
        self.psd_cursor_curve = self.psd_plot.plot(name="At cursor")
        self.psd_peak_dot = self.psd_plot.plot(pen=None, symbol="o", symbolSize=7)
        self.psd_msg = pg.TextItem("", anchor=(0.5, 0.5))
        self.psd_plot.addItem(self.psd_msg, ignoreBounds=True)
        self.splitter.addWidget(self.psd_plot)

        # 2) Optional Spectrogram below the line graph
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setLabel("left", "Frequency (Hz)")
        self.spec_plot.setLabel("bottom", "Time (s)")
        self.spec_plot.getPlotItem().getAxis("left").setWidth(52)
        self.spec_plot.setMouseEnabled(x=False, y=False)
        self.spec_plot.setMinimumHeight(110)
        self.spec_img = pg.ImageItem()
        self.spec_img.setLookupTable(pg.colormap.get("viridis").getLookupTable())
        self.spec_plot.addItem(self.spec_img)
        self.spec_cursor = pg.InfiniteLine(angle=90, movable=False)
        self.spec_cursor.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.spec_plot.addItem(self.spec_cursor, ignoreBounds=True)
        self.spec_plot.scene().sigMouseClicked.connect(self._on_spec_clicked)
        self.spec_plot.setVisible(False)
        self.splitter.addWidget(self.spec_plot)

        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)

        # ---- Bottom compact summary line
        footer = QHBoxLayout()
        footer.setContentsMargins(2, 0, 2, 0)
        footer.setSpacing(10)
        self.lbl_summary = QLabel("Open a recording to view spectral power")
        theme.set_role(self.lbl_summary, "muted")
        self.lbl_legend = QLabel("Solid: window mean  ·  Dashed: cursor")
        theme.set_role(self.lbl_legend, "muted")
        footer.addWidget(self.lbl_summary, 1)
        footer.addWidget(self.lbl_legend)
        root.addLayout(footer)

    def _toggle_spectrogram(self, show: bool):
        self.spec_plot.setVisible(show)
        if show:
            if self.height() < 460:
                self.resize(self.width(), 480)
            self.splitter.setSizes([250, 170])
        elif self.height() > 420:
            self.resize(self.width(), 340)

    def apply_theme(self):
        theme.style_plot(self.psd_plot)
        theme.style_plot(self.spec_plot)
        self.spec_plot.getPlotItem().showGrid(x=False, y=False)
        self.psd_msg.setColor(theme.MUTED)

        self.psd_mean_curve.setPen(pg.mkPen(theme.POWER_LINE, width=2.0))
        self.psd_cursor_curve.setPen(
            pg.mkPen(theme.POWER_INSTANT, width=1.4, style=Qt.PenStyle.DashLine)
        )
        self.psd_peak_dot.setSymbolBrush(theme.POWER_INSTANT)
        self.psd_peak_dot.setSymbolPen(pg.mkPen(theme.PLOT_BG, width=1))
        self.spec_cursor.setPen(pg.mkPen(theme.ACCENT, width=1.4, style=Qt.PenStyle.DashLine))

    # ------------------------------------------------------------------ live sync
    def schedule_refresh(self):
        if self.isVisible():
            self._timer.start()

    def on_main_view_changed(self):
        if self.isVisible() and self.chk_follow.isChecked():
            self._timer.start()

    def on_main_cursor_changed(self, t: float):
        if not self.isVisible():
            return
        self.spec_cursor.setPos(t)
        self._update_cursor_slice(t)

    def _on_spec_clicked(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton or not self.main.has_signal():
            return
        if not self.spec_plot.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = self.spec_plot.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
        t = float(np.clip(x, self.main.t0, self.main.t_end))
        self.main.set_cursor(t)

    def _clear_plots(self, message: str):
        self._last_data = None
        self.psd_mean_curve.setData([], [])
        self.psd_cursor_curve.setData([], [])
        self.psd_peak_dot.setData([], [])
        self.spec_img.clear()
        self.psd_plot.setXRange(0, 25, padding=0)
        self.psd_plot.setYRange(-60, 0, padding=0)
        self.psd_msg.setText(message)
        self.psd_msg.setPos(12.5, -30.0)
        self.lbl_summary.setText(message)

    def refresh(self):
        win = self.main
        if not win.has_signal():
            self._clear_plots("Open a recording to view spectral power")
            return

        lo, hi = win.plot.viewRange()[0]
        lo, hi = max(float(lo), float(win.t0)), min(float(hi), float(win.t_end))
        if hi - lo > SPEC_MAX_SEC:
            self._cancel_worker()
            self._clear_plots(f"Zoom to {SPEC_MAX_SEC / 60:.0f} min or less to compute spectral power")
            return

        n_samples = len(win.v)
        fs = float(win.fs or 100.0)
        a = max(0, min(n_samples, int((lo - win.t0) * fs)))
        b = max(a, min(n_samples, int((hi - win.t0) * fs)))
        if b - a < 64:
            self._clear_plots("Visible window is too short for spectral analysis")
            return

        self._cancel_worker()
        self._gen += 1
        gen = self._gen
        seg = win.v[a:b].copy()
        t_lo = float(win.t0) + a / fs
        t_hi = float(win.t0) + b / fs
        req_max = float(self.freq_combo.currentData() or 0.0)
        f_limit = min(fs / 2.0, req_max) if req_max > 0 else fs / 2.0

        def job(task: TaskWorker):
            if task.stopped():
                raise InterruptedError
            seg64 = seg.astype(np.float64)
            seg64 -= seg64.mean()
            nper = int(np.clip(len(seg64) // 120, 64, 512))
            nper = min(nper, len(seg64))
            noverlap = min(nper - 1, int(nper * 0.8)) if nper > 1 else 0
            nfft = max(512, nper)
            f, ts, sxx = sp_signal.spectrogram(
                seg64,
                fs=fs,
                nperseg=nper,
                noverlap=noverlap,
                nfft=nfft,
                scaling="density",
            )
            if task.stopped():
                raise InterruptedError
            keep = f <= f_limit + 1e-9
            if not np.any(keep) or len(ts) == 0:
                return None
            f_keep = f[keep]
            sxx_keep = np.maximum(sxx[keep], 1e-12)
            db = 10.0 * np.log10(sxx_keep)
            vmin, vmax = np.percentile(db, [5, 99.5])

            # Window-averaged spectral power (PSD in dB) vs frequency
            mean_psd = np.mean(sxx_keep, axis=1)
            mean_psd_db = 10.0 * np.log10(np.maximum(mean_psd, 1e-12))

            # Dominant frequency peak (excluding DC bin)
            band_mask = f_keep >= 0.4
            if not np.any(band_mask):
                band_mask = np.ones_like(f_keep, dtype=bool)
            peak_slice = np.where(band_mask)[0]
            best_idx = int(peak_slice[int(np.argmax(mean_psd_db[peak_slice]))])
            peak_hz = float(f_keep[best_idx])
            peak_db = float(mean_psd_db[best_idx])

            t_abs = t_lo + ts
            dt = float(ts[1] - ts[0]) if len(ts) > 1 else max(t_hi - t_lo, 1e-3)
            t_first = float(t_abs[0] - dt / 2.0) if len(ts) > 1 else t_lo
            width = float((t_abs[-1] - t_abs[0]) + dt) if len(ts) > 1 else max(t_hi - t_lo, 1e-3)
            f_max = float(f_keep[-1])

            if task.stopped():
                raise InterruptedError
            return {
                "gen": gen,
                "img": db.T.astype(np.float32),
                "db": db.astype(np.float32),
                "vmin": float(vmin),
                "vmax": float(vmax),
                "t_abs": t_abs.astype(np.float64),
                "t_first": t_first,
                "width": width,
                "t_lo": t_lo,
                "t_hi": t_hi,
                "f": f_keep.astype(np.float64),
                "f_max": f_max,
                "mean_psd_db": mean_psd_db.astype(np.float64),
                "peak_hz": peak_hz,
                "peak_db": peak_db,
            }

        w = TaskWorker(job, "spec_power", self)
        w.done.connect(self._on_ready)
        w.finished.connect(self._on_worker_finished)
        self._worker = w
        w.start()

    def _cancel_worker(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()

    @pyqtSlot()
    def _on_worker_finished(self):
        w = self.sender()
        if w is self._worker:
            self._worker = None
        if isinstance(w, TaskWorker):
            w.deleteLater()

    @pyqtSlot(object)
    def _on_ready(self, data):
        if data is None or data["gen"] != self._gen or not self.isVisible():
            return
        self._last_data = data
        self.psd_msg.setText("")

        # Main spectral power line plot: Frequency (Hz) on X, Power (dB) on Y
        f = data["f"]
        psd = data["mean_psd_db"]
        self.psd_mean_curve.setData(f, psd)
        self.psd_peak_dot.setData([data["peak_hz"]], [data["peak_db"]])
        self.psd_plot.setXRange(0.0, data["f_max"], padding=0.01)
        if len(psd):
            y_lo, y_hi = float(np.min(psd)), float(np.max(psd))
            y_pad = max(2.0, (y_hi - y_lo) * 0.12)
            self.psd_plot.setYRange(y_lo - y_pad, y_hi + y_pad, padding=0)

        # Optional spectrogram below
        self.spec_img.setImage(
            data["img"], autoLevels=False, levels=(data["vmin"], max(data["vmax"], data["vmin"] + 1.0))
        )
        self.spec_img.setRect(data["t_first"], 0.0, data["width"], data["f_max"])
        self.spec_plot.setXRange(data["t_lo"], data["t_hi"], padding=0)
        self.spec_plot.setYRange(0.0, data["f_max"], padding=0)

        cur_t = float(self.main.cursor_t)
        self.spec_cursor.setPos(cur_t)
        self._update_cursor_slice(cur_t)

    def _update_cursor_slice(self, t: float):
        data = self._last_data
        if data is None:
            return
        dur = data["t_hi"] - data["t_lo"]
        base = f"Peak: {data['peak_hz']:.2f} Hz ({data['peak_db']:.1f} dB)  ·  Window: {data['t_lo']:.1f}–{data['t_hi']:.1f} s ({dur:.1f} s)"
        t_abs = data["t_abs"]
        if len(t_abs) == 0 or t < data["t_lo"] or t > data["t_hi"]:
            self.psd_cursor_curve.setData([], [])
            self.lbl_summary.setText(base)
            return
        idx = int(np.clip(np.searchsorted(t_abs, t), 0, len(t_abs) - 1))
        if idx > 0 and abs(t_abs[idx - 1] - t) < abs(t_abs[idx] - t):
            idx -= 1
        slice_db = data["db"][:, idx]
        self.psd_cursor_curve.setData(data["f"], slice_db)
        self.lbl_summary.setText(f"{base}  ·  Cursor: {t:.2f} s")

    # ------------------------------------------------------------------ lifecycle
    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self.refresh)

    def shutdown(self):
        self._timer.stop()
        self._gen += 1
        w = self._worker
        if w is not None:
            for sig in (w.done, w.finished):
                try:
                    sig.disconnect()
                except (TypeError, RuntimeError):
                    pass
            w.stop()
            if w.isRunning():
                w.wait(5000)
            w.deleteLater()
            self._worker = None

    def closeEvent(self, ev):
        self._timer.stop()
        self._cancel_worker()
        super().closeEvent(ev)
