"""UI controllers and dataset-filter adapters extracted from EPGStudio."""
from __future__ import annotations

import bisect
import json
import os
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer, pyqtSlot
from PyQt6.QtWidgets import QDialog, QFileDialog, QMessageBox
from scipy import signal as sp_signal

from . import disco, theme
from .dataset_selection import DatasetFilter, dataset_group_for, filter_recordings
from .decoding import DecoderConfig
from .epg_io import (
    AnnotationPoint,
    DiscoveryReport,
    END_CODES,
    GUIDELINES,
    Recording,
    _ana_dirs_for,
    check_rules,
    default_end_code,
    dense_to_points,
    discover_recordings,
    find_ana,
    hour_number,
    hourly_sequence,
    match_key,
    merge_consecutive,
    points_to_dense,
    read_ana,
    read_recording_fs,
    read_signal_file,
    read_signal_files,
    scan_recordings,
    signal_file_dialog_filter,
    waveform_name,
    write_ana,
)
from .metrics import evaluate
from .settings_dialog import key_text
from .widgets import envelope
from .workers import TaskWorker

SPEC_MAX_SEC = 1800.0
UNDO_LIMIT = 200
SPEC_CACHE_LIMIT = 16


# ---------------------------------------------------------------------------
# In-memory dataset selection helpers
# ---------------------------------------------------------------------------

def make_dataset_filter(
    include_datasets: Optional[List[str]] = None,
    exclude_datasets: Optional[List[str]] = None,
    include_names: Optional[Set[str]] = None,
    exclude_names: Optional[Set[str]] = None,
    include_uids: Optional[Set[str]] = None,
    exclude_uids: Optional[Set[str]] = None,
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> DatasetFilter:
    return DatasetFilter(
        include_datasets=include_datasets,
        exclude_datasets=exclude_datasets,
        include_names=include_names,
        exclude_names=exclude_names,
        include_uids=include_uids,
        exclude_uids=exclude_uids,
        root=root,
        roots=list(roots) if roots is not None else None,
    )


def get_dataset_group(
    rec: Recording,
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> str:
    return dataset_group_for(rec, root=root, roots=roots)


def apply_dataset_filter(recordings: Sequence[Recording], flt: Optional[DatasetFilter]) -> List[Recording]:
    return list(filter_recordings(recordings, flt))


# ---------------------------------------------------------------------------
# Plot, Hover & Async Spectrogram Controller
# ---------------------------------------------------------------------------

class PlotViewportController(QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def _on_region_changed(self):
        win = self.win
        lo, hi = win.region.getRegion()
        win.plot.blockSignals(True)
        win.plot.setXRange(lo, hi, padding=0)
        win.plot.blockSignals(False)
        self._after_view_change(lo, hi)

    def _on_xrange_changed(self, _vb, rng):
        win = self.win
        lo, hi = float(rng[0]), float(rng[1])
        win.region.blockSignals(True)
        win.region.setRegion([max(win.t0, lo), min(win.t_end, hi)] if win.has_signal() else [lo, hi])
        win.region.blockSignals(False)
        self._after_view_change(lo, hi)

    def set_x_window(self, sec: Optional[float]):
        win = self.win
        if not win.has_signal():
            return
        if sec is None:
            win.plot.setXRange(win.t0, win.t_end, padding=0)
            return
        w = min(float(sec), win.t_end - win.t0)
        lo, hi = win.plot.viewRange()[0]
        start = win.cursor_t - 0.25 * w if lo <= win.cursor_t <= hi else lo
        start = float(np.clip(start, win.t0, max(win.t0, win.t_end - w)))
        win.plot.setXRange(start, start + w, padding=0)

    def _sync_xwin_buttons(self, lo: float, hi: float):
        win = self.win
        if not win.has_signal():
            win.xwin_label.setText("")
            return
        w = hi - lo
        if w < 120:
            txt = f"{w:.1f} s"
        elif w < 7200:
            txt = f"{w / 60:.1f} min"
        else:
            txt = f"{w / 3600:.2f} h"
        win.xwin_label.setText(f"view {txt}")

    def _sync_x_scroll(self, lo: float, hi: float):
        win = self.win
        sb = getattr(win, "x_scroll", None)
        if sb is None:
            return
        sb.blockSignals(True)
        dur = float(win.t_end - win.t0) if win.has_signal() else 0.0
        if dur <= 0.0:
            sb.setRange(0, 0)
            sb.setPageStep(1)
            sb.setValue(0)
            sb.setEnabled(False)
        else:
            steps = 10000
            w = max(1e-6, min(float(hi - lo), dur))
            page = max(1, int(round((w / dur) * steps)))
            max_val = max(0, steps - page)
            val = int(np.clip(round(((float(lo) - float(win.t0)) / dur) * steps), 0, max_val))
            sb.setRange(0, max_val)
            sb.setPageStep(page)
            sb.setSingleStep(max(1, page // 10))
            sb.setValue(val)
            sb.setEnabled(max_val > 0)
        sb.blockSignals(False)

    def _on_x_scroll(self, val: int):
        win = self.win
        if not win.has_signal():
            return
        dur = float(win.t_end - win.t0)
        if dur <= 0.0:
            return
        lo, hi = win.plot.viewRange()[0]
        w = max(1e-6, min(float(hi - lo), dur))
        new_lo = float(win.t0) + (val / 10000.0) * dur
        new_lo = float(np.clip(new_lo, win.t0, max(win.t0, win.t_end - w)))
        win.plot.setXRange(new_lo, new_lo + w, padding=0)

    def _after_view_change(self, lo: float, hi: float):
        win = self.win
        self._sync_xwin_buttons(lo, hi)
        self._sync_x_scroll(lo, hi)
        if win.stitch and len(win.hour_paths) > 1:
            starts = getattr(win, "hour_starts", None)
            if starts and len(starts) == len(win.hour_paths):
                h = int(np.clip(bisect.bisect_right(starts, (lo + hi) / 2) - 1, 0, len(win.hour_paths) - 1))
            else:
                h = int(np.clip(((lo + hi) / 2 - win.t0) // 3600, 0, len(win.hour_paths) - 1))
            if h != win.hour_idx:
                win.hour_idx = h
                win._update_hour_label()
        if win.act_spec.isChecked():
            win._spec_timer.start()
        dlg = getattr(win, "_spec_power_dlg", None)
        if dlg is not None:
            dlg.on_main_view_changed()

    def _on_overview_clicked(self, ev):
        win = self.win
        if ev.button() != Qt.MouseButton.LeftButton or not win.has_signal():
            return
        x = win.overview.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
        lo, hi = win.region.getRegion()
        if lo <= x <= hi and not ev.double():
            return
        w = hi - lo
        new_lo = float(np.clip(x - w / 2, win.t0, max(win.t0, win.t_end - w)))
        win.plot.setXRange(new_lo, new_lo + w, padding=0)
        ev.accept()

    def pan(self, frac: float):
        win = self.win
        lo, hi = win.plot.viewRange()[0]
        w = hi - lo
        new_lo = lo + w * frac
        if win.has_signal():
            new_lo = float(np.clip(new_lo, win.t0, max(win.t0, win.t_end - w)))
        win.plot.setXRange(new_lo, new_lo + w, padding=0)

    def zoom(self, factor: float):
        win = self.win
        lo, hi = win.plot.viewRange()[0]
        c = win.cursor_t if lo <= win.cursor_t <= hi else (lo + hi) / 2
        w = (hi - lo) * factor
        win.plot.setXRange(c - (c - lo) * factor, c - (c - lo) * factor + w, padding=0)

    def jump_marker(self, direction: int):
        win = self.win
        times = [p.time_sec for p in win.manual if not p.is_end]
        if not times:
            return
        lo, hi = win.plot.viewRange()[0]
        ref = win.cursor_t if lo <= win.cursor_t <= hi else (lo if direction > 0 else hi)
        if direction > 0:
            i = bisect.bisect_right(times, ref + 1e-3)
        else:
            i = bisect.bisect_left(times, ref - 1e-3) - 1
        if 0 <= i < len(times):
            self.center_on(float(times[i]))
            self.set_cursor(float(times[i]))

    def center_on(self, t: float):
        win = self.win
        lo, hi = win.plot.viewRange()[0]
        if lo + 0.1 * (hi - lo) <= t <= hi - 0.1 * (hi - lo):
            return
        w = hi - lo
        win.plot.setXRange(t - 0.3 * w, t + 0.7 * w, padding=0)

    def set_cursor(self, t: float):
        win = self.win
        win.cursor_t = float(t)
        win.cursor_line.setPos(t)
        win.cursor_line.label.setText(f"{t:.2f} s")
        self._update_cursor_status()
        dlg = getattr(win, "_spec_power_dlg", None)
        if dlg is not None:
            dlg.on_main_cursor_changed(win.cursor_t)

    def pan_y(self, frac: float):
        win = self.win
        win.y_center = float(np.clip(win.y_center + frac * win.y_half, -100.0, 100.0))
        self._apply_y()

    def zoom_y(self, factor: float):
        win = self.win
        win.y_half = float(np.clip(win.y_half * factor, 0.01, 100.0))
        self._apply_y()

    def _apply_y(self):
        win = self.win
        lo, hi = win.y_center - win.y_half, win.y_center + win.y_half
        win.plot.setYRange(lo, hi, padding=0)
        win.overview.setYRange(lo, hi, padding=0.02)
        win.y_scroll.blockSignals(True)
        win.y_scroll.setPageStep(max(10, int(win.y_half * 200)))
        win.y_scroll.setValue(int(np.clip(-win.y_center * 100, -10000, 10000)))
        win.y_scroll.blockSignals(False)
        win.y_span.blockSignals(True)
        win.y_span.setValue(win.y_half)
        win.y_span.blockSignals(False)

    def _on_y_span(self, val: float):
        self.win.y_half = float(val)
        self._apply_y()

    def _on_y_scroll(self, val: int):
        self.win.y_center = -val / 100.0
        self._apply_y()

    def fit_y(self, whole: bool = False):
        win = self.win
        if not win.has_signal():
            return
        if whole:
            seg = win.v
        else:
            lo, hi = win.plot.viewRange()[0]
            a = int(np.clip((lo - win.t0) * win.fs, 0, len(win.v) - 1))
            b = int(np.clip((hi - win.t0) * win.fs, a + 1, len(win.v)))
            seg = win.v[a:b]
        seg = seg[:: max(1, len(seg) // 200000)]
        p1, p99 = np.percentile(seg, [0.5, 99.5])
        win.y_center = float((p1 + p99) / 2)
        win.y_half = float(max((p99 - p1) / 2 * 1.15, 0.02))
        self._apply_y()

    def handle_viewport_event(self, obj: QObject, ev: QEvent) -> Optional[bool]:
        win = self.win
        if obj is win.plot.viewport() and ev.type() == QEvent.Type.Wheel:
            mods = ev.modifiers()
            dy = ev.angleDelta().y() or ev.angleDelta().x()
            if mods & Qt.KeyboardModifier.ShiftModifier and dy:
                win.y_center += (dy / 120.0) * win.y_half * 0.2
                self._apply_y()
                return True
            if mods & Qt.KeyboardModifier.ControlModifier and dy:
                win.y_half = float(np.clip(win.y_half * (0.85 if dy > 0 else 1 / 0.85), 0.01, 100))
                self._apply_y()
                return True
        return None

    def _on_mouse_moved(self, evt):
        win = self.win
        if not win.has_signal():
            return
        pos = evt[0]
        if not win.plot.sceneBoundingRect().contains(pos):
            return
        x = win.plot.getPlotItem().vb.mapSceneToView(pos).x()
        win.hover_t = float(np.clip(x, win.t0, win.t_end))
        win.hover_line.setPos(win.hover_t)
        self._update_cursor_status()

    def _on_plot_clicked(self, ev):
        win = self.win
        if ev.button() != Qt.MouseButton.LeftButton or ev.isAccepted() or not win.has_signal():
            return
        if not win.plot.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = win.plot.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
        self.set_cursor(float(np.clip(x, win.t0, win.t_end)))
        win.manual_markers.set_selected(-1)
        win.plot.setFocus()

    def rebuild_time_caches(self):
        win = self.win
        win._manual_times = [float(p.time_sec) for p in win.manual]
        win._pred_times = [float(p.time_sec) for p in win.pred]

    def _state_at(
        self,
        pts: Sequence[AnnotationPoint],
        t: float,
        times: Optional[Sequence[float]] = None,
    ) -> str:
        if not pts:
            return "–"
        win = self.win
        if times is None:
            if pts is win.manual and len(win._manual_times) == len(pts):
                times = win._manual_times
            elif pts is win.pred and len(win._pred_times) == len(pts):
                times = win._pred_times
            else:
                times = [p.time_sec for p in pts]
        i = bisect.bisect_right(times, t + 1e-6) - 1
        return waveform_name(pts[i].code) if i >= 0 and not pts[i].is_end else "–"

    def _update_cursor_status(self):
        win = self.win
        if not win.has_signal():
            return
        t = win.hover_t
        i = int(np.clip(round((t - win.t0) * win.fs), 0, len(win.v) - 1))
        parts = [
            f"cursor {win.cursor_t:.2f} s",
            f"mouse {t:.2f} s",
            f"{win.v[i]:+.3f} V",
            f"manual {self._state_at(win.manual, t, win._manual_times if len(win._manual_times) == len(win.manual) else None)}",
        ]
        if win.pred:
            parts.append(
                f"predicted {self._state_at(win.pred, t, win._pred_times if len(win._pred_times) == len(win.pred) else None)}"
            )
        win.status_cursor.setText("   ·   ".join(parts))

    def _toggle_spec(self, on: bool):
        win = self.win
        win.spec.setVisible(on)
        if on:
            self.update_spectrogram()
        else:
            win._spec_gen += 1
            win._spec_timer.stop()
            if win._spec_worker is not None and win._spec_worker.isRunning():
                win._spec_worker.stop()

    def clear_spectrogram_cache(self):
        self.win._spec_cache.clear()

    def update_spectrogram(self) -> Optional[TaskWorker]:
        win = self.win
        if not win.has_signal() or win.spec.isHidden():
            return None
        lo, hi = win.plot.viewRange()[0]
        lo, hi = max(lo, win.t0), min(hi, win.t_end)
        if hi - lo > SPEC_MAX_SEC:
            win._spec_gen += 1
            if win._spec_worker is not None and win._spec_worker.isRunning():
                win._spec_worker.stop()
            win.spec_img.clear()
            win.spec_msg.setText(f"Zoom to {SPEC_MAX_SEC / 60:.0f} min or less to compute the spectrogram")
            win.spec_msg.setPos((lo + hi) / 2, 12.5)
            return None
        win.spec_msg.setText("")
        n_samples = len(win.v)
        a = max(0, min(n_samples, int((lo - win.t0) * win.fs)))
        b = max(a, min(n_samples, int((hi - win.t0) * win.fs)))
        if b - a < 128:
            return None

        key = (win.file_path, win.hour_idx if not win.stitch else -1, round(float(win.fs), 4), a, b)
        cached = win._spec_cache.get(key)
        if cached is not None:
            win._spec_gen += 1
            if win._spec_worker is not None and win._spec_worker.isRunning():
                win._spec_worker.stop()
            win._spec_cache.move_to_end(key)
            img_data, vmin, vmax, t_first, width, f_max = cached
            win.spec_img.setImage(img_data, autoLevels=False, levels=(vmin, max(vmax, vmin + 1.0)))
            win.spec_img.setRect(t_first, 0.0, width, f_max)
            return None

        win._spec_gen += 1
        gen = win._spec_gen
        if win._spec_worker is not None and win._spec_worker.isRunning():
            win._spec_worker.stop()

        seg = win.v[a:b].copy()
        fs = float(win.fs)
        t_lo = win.t0 + a / fs
        t_hi = win.t0 + b / fs

        def job(task: TaskWorker):
            if task.stopped():
                raise InterruptedError
            seg64 = seg.astype(np.float64)
            seg64 -= seg64.mean()
            nper = int(np.clip(len(seg64) // 150, 128, 512))
            f, ts, sxx = sp_signal.spectrogram(
                seg64, fs=fs, nperseg=nper, noverlap=int(nper * 0.8), nfft=max(512, nper)
            )
            if task.stopped():
                raise InterruptedError
            keep = f <= 25.0
            if not np.any(keep) or len(ts) == 0:
                return None
            db = 10.0 * np.log10(np.maximum(sxx[keep], 1e-12))
            vmin, vmax = np.percentile(db, [5, 99.5])
            img_data = db.T.astype(np.float32)
            t_first = t_lo + ts[0] - (ts[1] - ts[0]) / 2 if len(ts) > 1 else t_lo
            width = (ts[-1] - ts[0]) + (ts[1] - ts[0]) if len(ts) > 1 else max(t_hi - t_lo, 1e-3)
            f_max = float(f[keep][-1])
            if task.stopped():
                raise InterruptedError
            return (gen, key, img_data, float(vmin), float(vmax), float(t_first), float(width), f_max)

        w = TaskWorker(job, "spectrogram", win)
        w.done.connect(self._on_spectrogram_ready)
        win._spec_worker = w
        win._start_worker(w)
        return w

    @pyqtSlot(object)
    def _on_spectrogram_ready(self, payload):
        if payload is None:
            return
        win = self.win
        gen, key, img_data, vmin, vmax, t_first, width, f_max = payload
        if gen != win._spec_gen or not win.has_signal() or win.spec.isHidden():
            return
        win._spec_cache[key] = (img_data, vmin, vmax, t_first, width, f_max)
        win._spec_cache.move_to_end(key)
        while len(win._spec_cache) > SPEC_CACHE_LIMIT:
            win._spec_cache.popitem(last=False)
        win.spec_msg.setText("")
        win.spec_img.setImage(img_data, autoLevels=False, levels=(vmin, max(vmax, vmin + 1.0)))
        win.spec_img.setRect(t_first, 0.0, width, f_max)

    def _on_mode_changed(self):
        win = self.win
        win.view_mode = win.mode_combo.currentData()
        win.refresh_tracks()


# ---------------------------------------------------------------------------
# Annotation, Track & Marker Editing Controller
# ---------------------------------------------------------------------------

class AnnotationController(QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def load_ana_dialog(self):
        win = self.win
        path, _ = QFileDialog.getOpenFileName(
            win, "Load annotation", win.data_dir, "Stylet+ annotation (*.ANA *.ana);;All files (*)"
        )
        if not path:
            return
        try:
            ana = read_ana(path)
        except Exception as exc:
            QMessageBox.critical(win, "Could not read .ANA", str(exc))
            return
        if not ana.points:
            QMessageBox.warning(win, "Empty annotation", f"No rows could be read from\n{path}")
            return
        self._push_undo()
        win.manual = ana.points
        win.ana_path, win.ana_encoding, win.ana_end_code = path, ana.encoding, ana.end_code
        win._set_dirty(False)
        self.refresh_tracks()

    def load_pred_dialog(self):
        win = self.win
        path, _ = QFileDialog.getOpenFileName(
            win, "Load predicted annotation", win.data_dir, "Stylet+ annotation (*.ANA *.ana);;All files (*)"
        )
        if not path:
            return
        try:
            ana = read_ana(path)
        except Exception as exc:
            QMessageBox.critical(win, "Could not read .ANA", str(exc))
            return
        win.pred, win.pred_label = ana.points, os.path.basename(path)
        win.pred_path, win.pred_dirty = path, False
        if win.view_mode == "manual":
            win.mode_combo.setCurrentIndex(0)
        win.ann_tabs.setCurrentIndex(1)
        self.refresh_tracks()

    def _end_time(self) -> float:
        win = self.win
        ends = [p.time_sec for p in win.manual if p.is_end]
        body = [p.time_sec for p in win.manual if not p.is_end]
        last_body = max(body) if body else 0.0
        if ends:
            return max(ends[-1], last_body)
        signal_end = round(win.t_end, 2) if win.has_signal() else 0.0
        return max(signal_end, last_body)

    def _pred_end_time(self) -> float:
        win = self.win
        ends = [p.time_sec for p in win.pred if p.is_end]
        signal_end = round(win.t_end, 2) if win.has_signal() else 0.0
        return max(ends + [signal_end])

    def save_ana(self, ask: bool = False) -> bool:
        win = self.win
        if not win.has_signal() and not win.manual:
            return False
        path = win.ana_path
        if ask or not path:
            default = path or (os.path.splitext(win.hour_paths[0] if win.hour_paths else win.file_path)[0] + ".ANA")
            path, _ = QFileDialog.getSaveFileName(win, "Save annotation", default, "Stylet+ annotation (*.ANA)")
            if not path:
                return False
        ends = [p for p in win.manual if p.is_end]
        end_code = ends[-1].code if ends else win.ana_end_code
        win.ana_end_code = end_code
        try:
            write_ana(path, win.manual, self._end_time(), win.ana_encoding, end_code)
        except Exception as exc:
            QMessageBox.critical(win, "Could not save", str(exc))
            return False
        win.ana_path = path
        win.statusBar().showMessage(f"Saved {os.path.basename(path)}", 4000)
        win._set_dirty(False)
        win.refresh_dataset_summary()
        return True

    @staticmethod
    def _with_pred_suffix(path: str) -> str:
        base, ext = os.path.splitext(path)
        if not base.lower().endswith("_pred"):
            base += "_pred"
        return base + (ext if ext.lower() == ".ana" else ".ANA")

    def save_pred_ana(self, ask: bool = True) -> bool:
        win = self.win
        if not win.pred:
            QMessageBox.information(win, "No predictions", "Run a prediction or load a predicted .ANA first.")
            return False
        base = os.path.splitext(win.hour_paths[0] if win.hour_paths else win.file_path)[0]
        path = win.pred_path or (base + "_pred.ANA")
        if ask:
            path, _ = QFileDialog.getSaveFileName(
                win, "Save predictions (file name ends in _pred)", path, "Stylet+ annotation (*.ANA)"
            )
            if not path:
                return False
        path = self._with_pred_suffix(path)
        if win.ana_path and os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(win.ana_path)):
            QMessageBox.warning(win, "Choose another name", "That is the manual annotation file.")
            return False
        end = max([p.time_sec for p in win.pred if p.is_end] + [round(win.t_end, 2)])
        try:
            write_ana(path, win.pred, end)
        except Exception as exc:
            QMessageBox.critical(win, "Could not save", str(exc))
            return False
        win.pred_path, win.pred_dirty = path, False
        win.statusBar().showMessage(f"Saved predictions to {os.path.basename(path)}", 5000)
        self._update_track_labels()
        return True

    def _confirm_discard(self) -> bool:
        win = self.win
        if not win.dirty:
            return True
        r = QMessageBox.question(
            win,
            "Unsaved annotation",
            "Save changes to the annotation first?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        if r == QMessageBox.StandardButton.Save:
            return self.save_ana()
        return r == QMessageBox.StandardButton.Discard

    def refresh_tracks(self):
        win = self.win
        win.manual.sort(key=lambda p: p.time_sec)
        win.pred.sort(key=lambda p: p.time_sec)
        win.plot_ctrl.rebuild_time_caches()

        end = self._end_time() if (win.has_signal() or win.manual) else 0.0
        pred_end = self._pred_end_time() if (win.has_signal() or win.pred) else 0.0
        ends = [p for p in win.manual if p.is_end]
        if ends:
            win.ana_end_code = ends[-1].code
        has_manual = bool(win.manual) and (len(win.manual) > 1 or bool(win.ana_path) or win.dirty)
        show_m = win.view_mode == "manual" or (win.view_mode == "compare" and (has_manual or not win.pred))
        show_p = win.view_mode in ("compare", "pred") and bool(win.pred)
        split = show_m and show_p
        win.manual_band.set_y_frac((0.5, 1.0) if split else (0.0, 1.0))
        win.pred_band.set_y_frac((0.0, 0.5) if split else (0.0, 1.0))
        win.manual_band.set_points(win.manual if show_m else [], end)
        win.pred_band.set_points(win.pred if show_p else [], pred_end)
        visible_manual = list(range(len(win.manual)))
        win._marker_map = visible_manual if show_m else []
        win.manual_markers.set_points([win.manual[i] for i in win._marker_map])
        min_t = float(win.t0) if win.has_signal() else -np.inf
        max_t = float(win.t_end) if win.has_signal() else np.inf
        win.manual_markers.set_bounds(min_t, max_t)
        win.pred_markers.set_points([p for p in win.pred if not p.is_end] if show_p else [])
        use_manual_ov = win.view_mode != "pred" and (has_manual or not win.pred)
        ov_pts = win.manual if use_manual_ov else win.pred
        win.overview_band.set_points(ov_pts, end if use_manual_ov else pred_end)

        issues = {}
        for viol in check_rules(win.manual):
            issues.setdefault(viol.row, []).append(viol.message)
        win._issues = issues
        n_issue = sum(len(v) for v in issues.values())
        show_rules = bool(n_issue) and len(win.manual) > 1
        win.rules_label.setText(f"{n_issue} annotation rule issue{'s' if n_issue != 1 else ''} — show" if show_rules else "")
        win.rules_label.setVisible(show_rules)
        win.table_model.set_data(win.manual, win.pred, end, issues)
        win.table.setColumnHidden(4, not win.pred)
        win.table.setColumnHidden(5, not win.pred)
        win.table.sync_hidden_columns()
        win.pred_model.set_data(win.pred, win.manual if len(win.manual) > 1 else [], pred_end)
        win.pred_table.setColumnHidden(4, len(win.manual) <= 1)
        win.pred_table.setColumnHidden(5, len(win.manual) <= 1)
        win.pred_table.setColumnHidden(6, True)
        win.pred_table.sync_hidden_columns()
        self._update_track_labels()
        win.plot_ctrl._update_cursor_status()
        win._update_enabled()

    def _snapshot(self):
        win = self.win
        return ([p.copy() for p in win.manual], win.ana_path, win.ana_end_code)

    def _restore(self, snap):
        win = self.win
        if isinstance(snap, tuple) and len(snap) >= 3:
            win.manual, win.ana_path, win.ana_end_code = snap[0], snap[1], snap[2]
        elif isinstance(snap, tuple):
            win.manual, win.ana_path = snap
        else:
            win.manual = snap

    def _push_undo(self):
        win = self.win
        win.undo_stack.append(self._snapshot())
        if len(win.undo_stack) > UNDO_LIMIT:
            win.undo_stack.pop(0)
        win.redo_stack.clear()
        win._update_enabled()

    def undo(self):
        win = self.win
        if not win.undo_stack:
            return
        win.redo_stack.append(self._snapshot())
        self._restore(win.undo_stack.pop())
        win._set_dirty(True)
        self.refresh_tracks()

    def redo(self):
        win = self.win
        if not win.redo_stack:
            return
        win.undo_stack.append(self._snapshot())
        self._restore(win.redo_stack.pop())
        win._set_dirty(True)
        self.refresh_tracks()

    def set_end_marker(self, code: Optional[int] = None, t: Optional[float] = None, at_trace_end: bool = False):
        """Place or move the end-of-recording marker (code 12 or 99)."""
        win = self.win
        if not win.has_signal():
            return
        end_code = int(code if code is not None else win.ana_end_code)
        if end_code not in END_CODES:
            end_code = 12
        sig_end = round(win.t_end, 2)
        if at_trace_end:
            target_t = sig_end
        elif t is not None:
            target_t = round(float(t), 2)
        else:
            target_t = round(win.cursor_t if win.insert_at_cursor else win.hover_t, 2)
        if target_t <= win.t0:
            win.statusBar().showMessage(
                "Place the cursor after the start of the recording (or click '⇥ Trace end') to mark the recording end.",
                5000,
            )
            return
        target_t = min(target_t, sig_end)

        body = [p for p in win.manual if not p.is_end]
        after = [p for p in body if p.time_sec >= target_t - 1e-6]
        if after:
            if len(after) == len(body):
                win.statusBar().showMessage("Place the End marker after at least one waveform marker.", 5000)
                return
            r = QMessageBox.question(
                win,
                "End recording here?",
                f"There {'is' if len(after) == 1 else 'are'} {len(after)} manual marker{'s' if len(after) != 1 else ''} "
                f"at or after {target_t:.2f} s.\n\n"
                f"Placing an End ({end_code}) marker at {target_t:.2f} s will remove them (Ctrl+Z undoes). Continue?",
            )
            if r != QMessageBox.StandardButton.Yes:
                return
        keep = [p for p in body if p.time_sec < target_t - 1e-6]
        self._push_undo()
        win.manual = merge_consecutive(keep) + [AnnotationPoint(end_code, target_t, 0.0)]
        win.ana_end_code = end_code
        win._set_dirty(True)
        self.refresh_tracks()
        self._select_manual_at(target_t)
        win.statusBar().showMessage(f"Marked end of recording (code {end_code}) at {target_t:.2f} s", 4000)

    def insert_marker(self, code: int):
        win = self.win
        if not win.has_signal():
            return
        if int(code) in END_CODES:
            self.set_end_marker(int(code))
            return
        t = round(win.cursor_t if win.insert_at_cursor else win.hover_t, 2)
        if not (win.t0 <= t <= win.t_end):
            return
        ends = [p for p in win.manual if p.is_end]
        if ends and t >= ends[0].time_sec - 1e-6:
            win.statusBar().showMessage(
                f"Cannot place a waveform at or after the End marker ({ends[0].time_sec:.2f} s) — "
                "move or delete the End marker first.",
                5000,
            )
            return
        self._push_undo()
        existing = next((p for p in win.manual if abs(p.time_sec - t) < 0.05 and not p.is_end), None)
        if existing is not None:
            existing.code = code
        else:
            i = int(np.clip(round((t - win.t0) * win.fs), 0, len(win.v) - 1))
            win.manual.append(AnnotationPoint(code, t, float(win.v[i])))
        ends = [p for p in win.manual if p.is_end]
        win.manual = merge_consecutive([p for p in win.manual if not p.is_end]) + ends
        win._set_dirty(True)
        self.refresh_tracks()
        self._select_manual_at(t)

    def _select_manual_at(self, t: float):
        win = self.win
        for mi, idx in enumerate(win._marker_map):
            if abs(win.manual[idx].time_sec - t) < 0.006:
                win.manual_markers.set_selected(mi)
                self._select_table_row(idx)
                return

    def _selected_manual_index(self) -> int:
        win = self.win
        mi = win.manual_markers.selected
        if 0 <= mi < len(win._marker_map):
            return win._marker_map[mi]
        if win.ann_tabs.currentIndex() == 0:
            row = win.table.currentIndex().row()
            if 0 <= row < len(win.manual):
                return row
        return -1

    def delete_selected(self):
        win = self.win
        idx = self._selected_manual_index()
        if idx < 0:
            return
        self._push_undo()
        del win.manual[idx]
        win.manual_markers.set_selected(-1)
        win._set_dirty(True)
        self.refresh_tracks()

    def _set_code(self, idx: int, code: int):
        win = self.win
        if not (0 <= idx < len(win.manual)):
            return
        if win.manual[idx].is_end:
            if int(code) not in END_CODES:
                return
            self._push_undo()
            win.manual[idx].code = int(code)
            win.ana_end_code = int(code)
            win._set_dirty(True)
            self.refresh_tracks()
            return
        self._push_undo()
        win.manual[idx].code = code
        ends = [p for p in win.manual if p.is_end]
        win.manual = merge_consecutive([p for p in win.manual if not p.is_end]) + ends
        win._set_dirty(True)
        self.refresh_tracks()

    def _on_marker_moved(self, mi: int, t: float, finished: bool):
        win = self.win
        if not (0 <= mi < len(win._marker_map)):
            return
        idx = win._marker_map[mi]
        p = win.manual[idx]
        p.time_sec = t
        if p.is_end:
            p.voltage = 0.0
        else:
            i = int(np.clip(round((t - win.t0) * win.fs), 0, len(win.v) - 1)) if len(win.v) else 0
            p.voltage = float(win.v[i]) if len(win.v) else 0.0
        if 0 <= idx < len(win._manual_times):
            win._manual_times[idx] = float(t)
        if win.view_mode != "pred":
            win.manual_band.update_point_time(idx, t)
        label = f"End ({p.code})" if p.is_end else waveform_name(p.code)
        win.status_cursor.setText(f"moving {label} to {t:.2f} s")
        if finished:
            win._set_dirty(True)
            win.refresh_tracks()
            new_idx = win.manual.index(p) if p in win.manual else idx
            self._select_table_row(new_idx)

    def _on_marker_selected(self, mi: int):
        win = self.win
        if 0 <= mi < len(win._marker_map):
            self._select_table_row(win._marker_map[mi])

    def _select_table_row(self, row: int):
        win = self.win
        if not (0 <= row < win.table_model.rowCount()):
            return
        win.table.blockSignals(True)
        win.table.selectRow(row)
        win.table.scrollTo(win.table_model.index(row, 0))
        win.table.blockSignals(False)

    def _on_table_row(self, current, _prev):
        win = self.win
        row = current.row()
        if not (0 <= row < len(win.manual)):
            return
        t = win.manual[row].time_sec
        win.center_on(t)
        win.set_cursor(t)
        if row in win._marker_map:
            win.manual_markers.set_selected(win._marker_map.index(row))

    def _on_pred_table_row(self, current, _prev):
        win = self.win
        row = current.row()
        if 0 <= row < len(win.pred):
            t = win.pred[row].time_sec
            win.center_on(t)
            win.set_cursor(t)

    def _on_table_edit(self, row: int, col: int, value) -> bool:
        win = self.win
        if not (0 <= row < len(win.manual)):
            return False
        p = win.manual[row]
        if col == 1:
            code = int(value)
            if code == p.code:
                return False
            if p.is_end and code not in END_CODES:
                return False
            QTimer.singleShot(0, lambda r=row, c=code: self._set_code(r, c))
            return True
        if col == 2:
            try:
                t = round(float(str(value).replace(",", ".")), 2)
            except ValueError:
                return False
            if p.is_end:
                sig_end = round(win.t_end, 2)
                if not (win.t0 < t <= sig_end + 1e-6):
                    win.statusBar().showMessage(
                        f"{t:.2f} s is outside the loaded recording ({win.t0:.0f}–{sig_end:.2f} s)", 5000
                    )
                    return False
                t = min(t, sig_end)
                body_times = [q.time_sec for q in win.manual if not q.is_end]
                if body_times and t <= max(body_times):
                    win.statusBar().showMessage(
                        f"End marker must be after the last waveform marker ({max(body_times):.2f} s)", 5000
                    )
                    return False
                self._push_undo()
                p.time_sec = t
                p.voltage = 0.0
                win._set_dirty(True)
                QTimer.singleShot(
                    0,
                    lambda t_val=t: (self.refresh_tracks(), self._select_manual_at(t_val), win.center_on(t_val), win.set_cursor(t_val)),
                )
                return True
            ends = [q.time_sec for q in win.manual if q.is_end]
            upper = min(ends[0], win.t_end) if ends else win.t_end
            if not (win.t0 <= t < upper):
                win.statusBar().showMessage(
                    f"{t:.2f} s is outside the allowed range ({win.t0:.0f}–{upper:.2f} s)", 5000
                )
                return False
            if any(abs(q.time_sec - t) < 0.005 for i, q in enumerate(win.manual) if i != row):
                win.statusBar().showMessage(f"There is already a marker at {t:.2f} s", 5000)
                return False
            self._push_undo()
            p.time_sec = t
            p.voltage = float(win.v[int(np.clip(round((t - win.t0) * win.fs), 0, len(win.v) - 1))])
            ends_pts = [q for q in win.manual if q.is_end]
            win.manual = merge_consecutive([q for q in win.manual if not q.is_end]) + ends_pts
            win._set_dirty(True)
            QTimer.singleShot(
                0,
                lambda t_val=t: (self.refresh_tracks(), self._select_manual_at(t_val), win.center_on(t_val), win.set_cursor(t_val)),
            )
            return True
        return False

    def _on_ann_tab_changed(self, idx: int):
        win = self.win
        if idx == 1 and win.view_mode == "manual":
            win.mode_combo.setCurrentIndex(0)

    def _update_track_labels(self):
        win = self.win
        n_m = sum(1 for p in win.manual if not p.is_end)
        n_p = sum(1 for p in win.pred if not p.is_end)
        win.ann_tabs.setTabText(0, f"Manual ({n_m}){' •' if win.dirty else ''}")
        win.ann_tabs.setTabText(1, f"Predicted ({n_p}){' •' if win.pred_dirty else ''}")
        if win.ana_path:
            m_txt = f"File: {os.path.basename(win.ana_path)}" + ("  ·  unsaved changes" if win.dirty else "  ·  saved")
        else:
            m_txt = "Not saved yet" + ("  ·  unsaved changes" if win.dirty else "")
        win.manual_info.setText(m_txt + "  ·  double-click Start or Wave to edit")
        if not win.pred:
            p_txt = "No predictions. Run one from the Predict tab or load a _pred.ANA file."
        else:
            src = win.pred_label or "predictions"
            where = (
                f"saved as {os.path.basename(win.pred_path)}"
                if win.pred_path and not win.pred_dirty
                else "not saved"
            )
            p_txt = f"Source: {src}  ·  {where}  ·  uncorrected"
        win.pred_info.setText(p_txt)

    def _code_menu(self, menu, idx: int):
        from .epg_io import waveforms

        p = self.win.manual[idx]
        if p.is_end:
            other = 99 if p.code == 12 else 12
            menu.addAction(f"Switch to End ({other})", lambda i=idx, c=other: self._set_code(i, c))
            if self.win.has_signal():
                menu.addAction(
                    "Move to end of trace",
                    lambda c=p.code: self.set_end_marker(c, at_trace_end=True),
                )
            menu.addSeparator()
            menu.addAction(
                "Delete end marker", lambda i=idx: (self.win.manual_markers.set_selected(-1), self._delete_index(i))
            )
            return

        sub = menu.addMenu("Change to")
        for w in waveforms(include_end=False):
            k = key_text(w.key)
            a = sub.addAction(f"{w.name}" + (f"\t{k}" if k else ""))
            a.triggered.connect(lambda _c=False, c=w.code, i=idx: self._set_code(i, c))
        menu.addAction(
            "Delete marker", lambda i=idx: (self.win.manual_markers.set_selected(-1), self._delete_index(i))
        )

    def _delete_index(self, idx: int):
        win = self.win
        if 0 <= idx < len(win.manual):
            self._push_undo()
            del win.manual[idx]
            win._set_dirty(True)
            self.refresh_tracks()

    def _marker_menu(self, mi: int, screen_pos):
        from PyQt6.QtWidgets import QMenu

        win = self.win
        if not (0 <= mi < len(win._marker_map)):
            return
        menu = QMenu(win)
        self._code_menu(menu, win._marker_map[mi])
        menu.exec(screen_pos)

    def _table_menu(self, pos):
        from PyQt6.QtWidgets import QMenu

        win = self.win
        row = win.table.indexAt(pos).row()
        if not (0 <= row < len(win.manual)):
            return
        menu = QMenu(win)
        self._code_menu(menu, row)
        menu.exec(win.table.viewport().mapToGlobal(pos))

    def _pred_table_menu(self, pos):
        from PyQt6.QtWidgets import QMenu

        win = self.win
        menu = QMenu(win)
        menu.addAction("Copy all predictions to manual", lambda: self.copy_predictions_to_manual(False))
        menu.addAction("Copy predictions in visible window to manual", lambda: self.copy_predictions_to_manual(True))
        menu.addSeparator()
        menu.addAction("Save predictions…", self.save_pred_ana)
        menu.exec(win.pred_table.viewport().mapToGlobal(pos))

    @staticmethod
    def _state_code_at(
        pts: Sequence[AnnotationPoint],
        t: float,
        times: Optional[Sequence[float]] = None,
    ) -> Optional[int]:
        if not pts:
            return None
        if times is None or len(times) != len(pts):
            times = [p.time_sec for p in pts]
        i = bisect.bisect_right(times, t + 1e-9) - 1
        if i < 0:
            return None
        return None if pts[i].is_end else pts[i].code

    def copy_predictions_to_manual(self, window_only: bool = False):
        win = self.win
        if not win.pred or not win.has_signal():
            return
        body = [p for p in win.pred if not p.is_end and win.t0 - 1e-6 <= p.time_sec < win.t_end]
        if not body:
            QMessageBox.information(
                win, "No predictions here", "There are no predictions for the loaded part of the recording."
            )
            return
        if window_only:
            lo, hi = win.plot.viewRange()[0]
            lo, hi = round(max(lo, win.t0), 2), round(min(hi, win.t_end), 2)
        else:
            lo = body[0].time_sec
            after = [p.time_sec for p in win.pred if p.is_end and p.time_sec > lo]
            hi = round(min(after[0] if after else win.t_end, win.t_end), 2)
        new = [p.copy() for p in win.pred if not p.is_end and lo <= p.time_sec < hi]
        start_code = self._state_code_at(win.pred, lo, win._pred_times)
        if start_code is not None and not any(abs(p.time_sec - lo) < 1e-6 for p in new):
            i = int(np.clip(round((lo - win.t0) * win.fs), 0, len(win.v) - 1))
            new.insert(0, AnnotationPoint(start_code, lo, float(win.v[i])))
        if not new:
            QMessageBox.information(win, "No predictions here", "There are no predictions in the visible window.")
            return
        self._push_undo()
        resume_code = self._state_code_at(win.manual, hi, win._manual_times)
        keep = [p for p in win.manual if not p.is_end and (p.time_sec < lo - 1e-6 or p.time_sec >= hi - 1e-6)]
        if hi < win.t_end - 1e-6 and resume_code is not None and not any(abs(p.time_sec - hi) < 1e-6 for p in keep):
            i = int(np.clip(round((hi - win.t0) * win.fs), 0, len(win.v) - 1))
            keep.append(AnnotationPoint(resume_code, hi, float(win.v[i])))
        body_merged = merge_consecutive(keep + new)
        last_body = body_merged[-1].time_sec if body_merged else win.t0
        ends = [p for p in win.manual if p.is_end]
        if ends:
            end_pt = ends[-1]
            if end_pt.time_sec <= last_body:
                end_pt = AnnotationPoint(end_pt.code, round(max(hi, last_body + 0.01), 2), 0.0)
            ends = [end_pt]
        win.manual = body_merged + ends
        win._set_dirty(True)
        if win.view_mode != "compare":
            win.mode_combo.setCurrentIndex(0)
        win.ann_tabs.setCurrentIndex(0)
        self.refresh_tracks()
        what = f"{lo:.1f}–{hi:.1f} s" if window_only else "the predicted span"
        win.statusBar().showMessage(
            f"Copied {len(new)} predicted markers over {what} into the manual track — "
            "drag them into place, then save (Ctrl+Z undoes)",
            8000,
        )

    def clear_predictions(self):
        win = self.win
        if (
            win.pred_dirty
            and win.pred
            and QMessageBox.question(
                win, "Clear predictions", "These predictions have not been saved. Clear them anyway?"
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        win.pred, win.pred_label, win.pred_path, win.pred_dirty = [], "", "", False
        self.refresh_tracks()

    def clear_manual(self, detach: bool = False):
        win = self.win
        n = sum(1 for p in win.manual if not p.is_end)
        if not win.has_signal() or (n <= 1 and not detach):
            return
        where = f" from {os.path.basename(win.ana_path)}" if win.ana_path else ""
        box = QMessageBox(win)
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
        win.manual = [AnnotationPoint(1, round(win.t0, 2), float(win.v[0]) if win.has_signal() else 0.0)]
        if detach:
            win.ana_path = ""
        win._set_dirty(True)
        win.ann_tabs.setCurrentIndex(0)
        self.refresh_tracks()
        win.statusBar().showMessage(f"Cleared {n} manual markers (Ctrl+Z to undo)", 6000)

    def show_rule_report(self):
        win = self.win
        viols = check_rules(win.manual)
        if not viols:
            QMessageBox.information(
                win, "Annotation rules", "No issues found against the DiscoEPG annotation guidelines."
            )
            return
        lines = [f"Row {v.row + 1} ({win.manual[v.row].time_sec:.2f} s): {v.message}" for v in viols[:60]]
        more = f"\n… and {len(viols) - 60} more" if len(viols) > 60 else ""
        box = QMessageBox(win)
        box.setWindowTitle("Annotation rules")
        box.setText(f"{len(viols)} issue(s) found. Rows are marked with ! in the table.")
        box.setInformativeText("Guidelines:\n" + "\n".join(f"• {g}" for g in GUIDELINES))
        box.setDetailedText("\n".join(lines) + more)
        box.exec()
        first = viols[0].row
        win.tabs.setCurrentIndex(0)
        self._select_table_row(first)
        win.center_on(win.manual[first].time_sec)
        win.set_cursor(win.manual[first].time_sec)


# ---------------------------------------------------------------------------
# Async Loading, Dataset Scan/Filtering, Training, Prediction & Menu Workflows
# ---------------------------------------------------------------------------

class WorkflowController(QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win = win

    # ---- recording load (async)
    def open_dialog(self):
        win = self.win
        if not win._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            win,
            "Open EPG recording",
            win.data_dir,
            signal_file_dialog_filter(),
        )
        if path:
            self.open_recording(path)

    def open_recording(self, path: str, keep_annotations: bool = False) -> TaskWorker:
        win = self.win
        win._load_gen += 1
        gen = win._load_gen

        if win._load_worker is not None and win._load_worker.isRunning():
            win._load_worker.stop()
        win._spec_gen += 1
        win._spec_timer.stop()
        if win._spec_worker is not None and win._spec_worker.isRunning():
            win._spec_worker.stop()

        stitch = bool(win.stitch)
        current_fs = float(win.fs)
        prev_hour0 = win.hour_paths[0] if win.hour_paths else ""
        win.status_file.setText(f"Loading {os.path.basename(path)}…")

        def job(task: TaskWorker):
            if task.stopped():
                raise InterruptedError
            paths, idx = hourly_sequence(path)
            if task.stopped():
                raise InterruptedError
            file_counts: List[Tuple[str, int]] = []
            if stitch and len(paths) > 1:
                chunks = []
                for p in paths:
                    chunk = read_signal_file(p)
                    file_counts.append((os.path.basename(p), len(chunk)))
                    chunks.append(chunk)
                v = np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.zeros(0, dtype=np.float32)
                hn = hour_number(paths[0])
                t0 = (hn - 1) * 3600.0 if hn else 0.0
            else:
                v = read_signal_file(path)
                file_counts.append((os.path.basename(path), len(v)))
                hn = hour_number(path)
                t0 = (hn - 1) * 3600.0 if hn else 0.0
            if len(v) == 0:
                raise ValueError("The file contains no samples.")
            if task.stopped():
                raise InterruptedError

            same_recording = bool(
                keep_annotations
                and prev_hour0
                and os.path.normcase(paths[0]) == os.path.normcase(prev_hour0)
            )
            fs = current_fs if keep_annotations else float(read_recording_fs(paths))
            t = t0 + np.arange(len(v), dtype=np.float64) / fs
            t_end = float(t[-1]) + 1.0 / fs
            hour_starts: List[float] = []
            acc = 0
            for _, cnt in file_counts:
                hour_starts.append(t0 + acc / fs)
                acc += cnt
            tx, vx = envelope(t, v)

            seg = v[:: max(1, len(v) // 200000)]
            p1, p99 = np.percentile(seg, [0.5, 99.5])
            y_center = float((p1 + p99) / 2)
            y_half = float(max((p99 - p1) / 2 * 1.15, 0.02))

            logs: List[str] = []
            manual: Optional[List[AnnotationPoint]] = None
            ana_path = ""
            ana_encoding = "utf-8"
            ana_end_code = default_end_code()
            pred: Optional[List[AnnotationPoint]] = None
            pred_label = ""
            pred_path = ""

            if not same_recording:
                found_ana = find_ana(path)
                if found_ana:
                    try:
                        ana = read_ana(found_ana)
                    except Exception as exc:
                        logs.append(f"Could not read {os.path.basename(found_ana)}: {exc}")
                        ana = None
                    if ana is not None and ana.points:
                        manual = ana.points
                        ana_path = found_ana
                        ana_encoding = ana.encoding
                        ana_end_code = ana.end_code
                if manual is None:
                    manual = [AnnotationPoint(1, round(t0, 2), float(v[0]) if len(v) else 0.0)]

                base = os.path.splitext(os.path.basename(paths[0]))[0]
                target = match_key(base)
                pred_found = False
                for d in _ana_dirs_for(os.path.dirname(paths[0]) or "."):
                    if pred_found or not os.path.isdir(d):
                        continue
                    for fname in sorted(os.listdir(d)):
                        b, ext = os.path.splitext(fname)
                        if ext.lower() != ".ana" or not b.lower().endswith("_pred"):
                            continue
                        if match_key(b[:-5]) != target:
                            continue
                        try:
                            p_ana = read_ana(os.path.join(d, fname))
                        except Exception:
                            continue
                        if p_ana.points:
                            pred = p_ana.points
                            pred_label = fname
                            pred_path = os.path.join(d, fname)
                            logs.append(f"Loaded existing predictions {fname}")
                            pred_found = True
                            break

            if task.stopped():
                raise InterruptedError
            return {
                "gen": gen,
                "path": path,
                "paths": paths,
                "idx": idx,
                "file_counts": file_counts,
                "hour_starts": hour_starts,
                "v": v,
                "t": t,
                "t0": t0,
                "t_end": t_end,
                "fs": fs,
                "tx": tx,
                "vx": vx,
                "y_center": y_center,
                "y_half": y_half,
                "same_recording": same_recording,
                "manual": manual,
                "ana_path": ana_path,
                "ana_encoding": ana_encoding,
                "ana_end_code": ana_end_code,
                "pred": pred,
                "pred_label": pred_label,
                "pred_path": pred_path,
                "logs": logs,
            }

        w = TaskWorker(job, "load", win)
        w._req_gen = gen
        w._req_path = path
        w.done.connect(self._on_recording_loaded)
        w.failed.connect(self._on_load_worker_failed)
        win._load_worker = w
        win._start_worker(w)
        return w

    @pyqtSlot(object)
    def _on_recording_loaded(self, payload: dict):
        win = self.win
        if payload["gen"] != win._load_gen:
            return
        win.plot_ctrl.clear_spectrogram_cache()

        path = payload["path"]
        paths = payload["paths"]
        win.fs = payload["fs"]
        win.file_path = path
        win.hour_paths, win.hour_idx = paths, payload["idx"]
        win.hour_starts = payload.get("hour_starts", [])
        win.v = payload["v"]
        win.t0 = payload["t0"]
        win.t = payload["t"]
        win.t_end = payload["t_end"]

        if not payload["same_recording"]:
            win.manual = payload["manual"] or []
            win.ana_path = payload["ana_path"]
            win.ana_encoding = payload["ana_encoding"]
            win.ana_end_code = payload["ana_end_code"]
            win.pred = payload["pred"] or []
            win.pred_label = payload["pred_label"]
            win.pred_path = payload["pred_path"]
            win.pred_dirty = False
            win.undo_stack.clear()
            win.redo_stack.clear()
            win.dirty = False

        for msg in payload["logs"]:
            win.log(msg)

        win.data_dir = os.path.dirname(path)
        win.settings.setValue("data_dir", win.data_dir)

        win.overview_curve.setData(payload["tx"], payload["vx"])
        win.curve.setData(win.t, win.v)
        span = max(1e-3, win.t_end - win.t0)
        win.plot.setLimits(
            xMin=win.t0,
            xMax=max(win.t_end, win.t0 + span),
            minXRange=max(1e-3, min(0.5, span)),
            maxXRange=span,
        )
        win.overview.setLimits(xMin=win.t0, xMax=win.t_end)
        win.overview.setXRange(win.t0, win.t_end, padding=0)
        win.region.setBounds([win.t0, win.t_end])
        win.plot.setXRange(win.t0, min(win.t_end, win.t0 + 300.0), padding=0)
        win.set_cursor(win.t0)
        win.y_center = payload["y_center"]
        win.y_half = payload["y_half"]
        win._apply_y()
        self._update_hour_label()

        name = os.path.splitext(os.path.basename(path))[0]
        hours = f"{len(paths)} hourly files" if (win.stitch and len(paths) > 1) else os.path.basename(path)
        ana = f" · {os.path.basename(win.ana_path)}" if win.ana_path else " · no .ANA found"
        total_sec = len(win.v) / win.fs
        win.status_file.setText(f"{name} · {hours} · {total_sec / 3600:.2f} h at {win.fs:g} Hz{ana}")
        tip_lines = [f"{name}: {len(win.v):,} samples ({total_sec:.2f} s, {total_sec / 3600:.2f} h) at {win.fs:g} Hz"]
        for fname, cnt in payload.get("file_counts", ()):
            tip_lines.append(f"  {fname}: {cnt:,} samples ({cnt / win.fs:.2f} s)")
        win.status_file.setToolTip("\n".join(tip_lines))
        win.refresh_tracks()
        win._update_enabled()
        win.plot_ctrl._sync_x_scroll(*win.plot.viewRange()[0])
        if getattr(win, "_spec_power_dlg", None) is not None:
            win._spec_power_dlg.on_main_view_changed()
        win.plot.setFocus()

    @pyqtSlot(str)
    def _on_load_worker_failed(self, err: str):
        w = self.sender()
        if not isinstance(w, TaskWorker):
            return
        self._on_recording_failed(getattr(w, "_req_gen", -1), getattr(w, "_req_path", ""), err)

    def _on_recording_failed(self, gen: int, path: str, err: str):
        win = self.win
        if gen != win._load_gen:
            return
        if not win.has_signal():
            win.status_file.setText("No recording loaded")
        QMessageBox.critical(win, "Could not open recording", f"{os.path.basename(path)}\n\n{err}")

    def step_hour(self, delta: int):
        win = self.win
        if not win.hour_paths:
            return
        new = int(np.clip(win.hour_idx + delta, 0, len(win.hour_paths) - 1))
        if new == win.hour_idx:
            return
        if win.stitch and len(win.hour_paths) > 1:
            win.hour_idx = new
            starts = getattr(win, "hour_starts", None)
            start = starts[new] if (starts and new < len(starts)) else (win.t0 + new * 3600.0)
            width = min(3600.0, win.plot.viewRange()[0][1] - win.plot.viewRange()[0][0])
            win.plot.setXRange(start, min(win.t_end, start + width), padding=0)
            self._update_hour_label()
        else:
            self.open_recording(win.hour_paths[new], keep_annotations=True)

    def _update_hour_label(self):
        win = self.win
        n = len(win.hour_paths)
        win.hour_label.setText(f"Hour {win.hour_idx + 1}/{n}" if n > 1 else ("1 file" if n else "–"))
        win._update_enabled()

    # ---- dataset folders, async scan & in-memory filter
    def train_folders(self) -> List[str]:
        return [self.win.data_list.item(i).text() for i in range(self.win.data_list.count())]

    def _add_folder_item(self, d: str):
        self.win.data_list.addItem(d)
        self.win.data_list.item(self.win.data_list.count() - 1).setToolTip(d)

    def browse_data_dir(self):
        win = self.win
        start = self.train_folders()[-1] if self.train_folders() else win.data_dir
        d = QFileDialog.getExistingDirectory(win, "Folder with recordings and .ANA files", start)
        if d and d not in self.train_folders():
            self._add_folder_item(d)
            self.refresh_dataset_summary()

    def remove_data_dirs(self):
        win = self.win
        for item in win.data_list.selectedItems():
            win.data_list.takeItem(win.data_list.row(item))
        self.refresh_dataset_summary()

    def _scan_training_data(self) -> DiscoveryReport:
        return scan_recordings(self.train_folders(), recursive=self.win.data_recursive.isChecked())

    def browse_models_dir(self):
        win = self.win
        d = QFileDialog.getExistingDirectory(win, "Folder for trained models", win.models_edit.text())
        if d:
            win.models_edit.setText(d)
            self._on_models_dir_edited()

    def _on_models_dir_edited(self):
        win = self.win
        win.models_dir = win.models_edit.text().strip()
        win.settings.setValue("models_dir", win.models_dir)
        self.refresh_models()

    def refresh_dataset_summary(self) -> Optional[TaskWorker]:
        win = self.win
        folders = self.train_folders()
        recursive = win.data_recursive.isChecked()
        win.settings.setValue("train_folders", json.dumps(folders))
        win.settings.setValue("train_recursive", recursive)

        win._scan_gen += 1
        gen = win._scan_gen
        if win._scan_worker is not None and win._scan_worker.isRunning():
            win._scan_worker.stop()
        win._last_scan = None
        win._last_scan_key = None

        if not folders:
            win.data_summary.setText("Add one or more folders that contain recordings and .ANA files.")
            win.data_details_btn.setVisible(False)
            self._update_filter_summary()
            return None

        win.data_summary.setText("Scanning folders…")
        win.data_details_btn.setVisible(False)
        fallback_fs = float(win.fs or 100.0)
        key = (tuple(folders), recursive)

        def job(task: TaskWorker):
            if task.stopped():
                raise InterruptedError
            rep = scan_recordings(folders, recursive=recursive)
            if task.stopped():
                raise InterruptedError
            hours = 0.0
            for r in rep.recordings:
                try:
                    r_fs = getattr(r, "fs", fallback_fs) or fallback_fs
                    hours += sum(max(0, os.path.getsize(p) - 64) for p in r.signal_paths) / 4 / r_fs / 3600
                except OSError:
                    pass
            n_dirs = len({os.path.dirname(r.signal_paths[0]) for r in rep.recordings}) if rep.recordings else 0
            if task.stopped():
                raise InterruptedError
            return (gen, key, rep, hours, n_dirs)

        w = TaskWorker(job, "scan", win)
        w._scan_gen = gen
        w.done.connect(self._on_dataset_scanned)
        w.failed.connect(self._on_scan_worker_failed)
        win._scan_worker = w
        win._start_worker(w)
        return w

    @pyqtSlot(object)
    def _on_dataset_scanned(self, payload):
        win = self.win
        gen, key, rep, hours, n_dirs = payload
        if gen != win._scan_gen:
            return
        win._last_scan = rep
        win._last_scan_key = key
        text = (
            f"{len(rep.recordings)} annotated recordings in {n_dirs} folder{'s' if n_dirs != 1 else ''}, ≈{hours:.1f} h"
            if rep.recordings
            else f"No recordings with matching .ANA files ({rep.folders_scanned} folders searched)."
        )
        issues = []
        if rep.unmatched_signals:
            issues.append(f"{len(rep.unmatched_signals)} recording(s) without an .ANA")
        if rep.unmatched_anas:
            issues.append(f"{len(rep.unmatched_anas)} .ANA without a recording")
        if issues:
            text += f"<br><span style='color:{theme.WARNING}'>{' · '.join(issues)}</span>"
        win.data_summary.setText(text)
        win.data_summary.setTextFormat(Qt.TextFormat.RichText)
        win.data_details_btn.setVisible(bool(rep.recordings or issues))
        self._update_filter_summary()

    @pyqtSlot(str)
    def _on_scan_worker_failed(self, err: str):
        w = self.sender()
        if not isinstance(w, TaskWorker):
            return
        self._on_dataset_scan_failed(getattr(w, "_scan_gen", -1), err)

    def _on_dataset_scan_failed(self, gen: int, err: str):
        win = self.win
        if gen != win._scan_gen:
            return
        win.data_summary.setText(f"<span style='color:{theme.DANGER}'>Scan failed: {err.splitlines()[0]}</span>")
        win.data_summary.setTextFormat(Qt.TextFormat.RichText)
        win.log(f"Dataset scan failed: {err}")

    def get_dataset_filter(self):
        win = self.win
        return make_dataset_filter(
            exclude_datasets=sorted(win._excluded_datasets) or None,
            exclude_names=set(win._excluded_names) or None,
            exclude_uids=set(getattr(win, "_excluded_uids", ())) or None,
            roots=self.train_folders() or None,
        )

    def set_dataset_filter(
        self,
        exclude_datasets: Optional[Iterable[str]] = None,
        exclude_names: Optional[Iterable[str]] = None,
        exclude_uids: Optional[Iterable[str]] = None,
    ):
        win = self.win
        win._excluded_datasets = {str(x) for x in (exclude_datasets or ())}
        win._excluded_names = {str(x) for x in (exclude_names or ())}
        win._excluded_uids = {str(x) for x in (exclude_uids or ()) if str(x)}
        self._update_filter_summary()

    def reset_dataset_filter(self):
        self.set_dataset_filter(set(), set(), set())

    def filter_recordings_in_memory(self, recordings: Sequence[Recording]) -> List[Recording]:
        return apply_dataset_filter(recordings, self.get_dataset_filter())

    def _update_filter_summary(self):
        win = self.win
        if not hasattr(win, "filter_summary"):
            return
        excluded_uids = getattr(win, "_excluded_uids", set())
        has_filter = bool(win._excluded_datasets or win._excluded_names or excluded_uids)
        rep = getattr(win, "_last_scan", None)
        if not has_filter:
            if rep is not None and rep.recordings:
                win.filter_summary.setText(
                    f"Subset filter: all {len(rep.recordings)} recording(s) included (in memory)"
                )
            else:
                win.filter_summary.setText("Subset filter: all recordings included")
            return
        parts = []
        if win._excluded_datasets:
            n_ds = len(win._excluded_datasets)
            parts.append(f"{n_ds} dataset{'s' if n_ds != 1 else ''} excluded")
        n_rec = len(win._excluded_names) + len(excluded_uids)
        if n_rec:
            parts.append(f"{n_rec} recording{'s' if n_rec != 1 else ''} excluded")
        detail = ", ".join(parts)
        if rep is not None:
            kept = len(self.filter_recordings_in_memory(rep.recordings))
            win.filter_summary.setText(f"Subset filter: {kept} / {len(rep.recordings)} included ({detail})")
        else:
            win.filter_summary.setText(f"Subset filter active ({detail})")

    def show_dataset_details(self, focus_matched: bool = False):
        from .dataset_dialog import DatasetReportDialog, STATUS_MATCHED

        win = self.win
        folders = self.train_folders()
        recursive = win.data_recursive.isChecked()
        scan_key = (tuple(folders), recursive)
        if getattr(win, "_last_scan", None) is not None and getattr(win, "_last_scan_key", None) == scan_key:
            rep = win._last_scan
        else:
            rep = self._scan_training_data()
            win._last_scan = rep
            win._last_scan_key = scan_key
        dlg = DatasetReportDialog(
            win,
            rep,
            folders,
            recursive,
            win.fs,
            excluded_datasets=win._excluded_datasets,
            excluded_names=win._excluded_names,
            excluded_uids=getattr(win, "_excluded_uids", ()),
            selection_mode=True,
        )
        if focus_matched:
            idx = dlg.filter_status.findData(STATUS_MATCHED)
            if idx >= 0:
                dlg.filter_status.setCurrentIndex(idx)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.set_dataset_filter(
                dlg.selected_excluded_datasets,
                dlg.selected_excluded_names,
                dlg.selected_excluded_uids,
            )

    def open_dataset_filter(self):
        self.show_dataset_details(focus_matched=True)

    # ---- training
    def _refresh_start_options(self):
        win = self.win
        if not hasattr(win, "start_mode"):
            return
        kind = win.model_kind.currentData()
        resume_item = win.start_mode.model().item(2)
        resume_item.setEnabled(kind == "segmenter")
        if kind != "segmenter" and win.start_mode.currentData() == "resume":
            win.start_mode.setCurrentIndex(0)
        mode = win.start_mode.currentData()
        win._start_form.setRowVisible(win.start_ckpt_row, mode != "scratch")
        win.start_info.setVisible(mode != "scratch")
        from .inference import list_runs

        current = win.start_ckpt.currentData()
        win.start_ckpt.blockSignals(True)
        win.start_ckpt.clear()
        if mode != "scratch":
            for info in list_runs(win.models_edit.text().strip()):
                if info.kind != kind:
                    continue
                run_dir = os.path.dirname(info.path)
                if mode == "resume" and not os.path.isfile(os.path.join(run_dir, "last_model.pt")):
                    continue
                win.start_ckpt.addItem(info.title, info.path)
            for p in getattr(win, "_extra_start_ckpts", []):
                if mode == "finetune":
                    win.start_ckpt.addItem("File: " + os.path.basename(p), p)
            i = win.start_ckpt.findData(current)
            win.start_ckpt.setCurrentIndex(i if i >= 0 else 0)
        win.start_ckpt.blockSignals(False)
        locked = mode == "resume"
        win.data_group.setEnabled(not locked)
        for wdg in (
            win.seg_batch,
            win.seg_crop,
            win.seg_lr,
            win.seg_split,
            win.seg_val,
            win.seg_patience,
            win.seg_width,
            win.seg_rare,
            win.seg_seed,
        ):
            wdg.setEnabled(not locked)
        win.seg_width.setEnabled(mode == "scratch")
        for wdg in (win.disco_arch, win.disco_method):
            wdg.setEnabled(mode == "scratch")
        self._on_start_ckpt_changed()

    def _browse_start_ckpt(self):
        win = self.win
        path, _ = QFileDialog.getOpenFileName(
            win, "Checkpoint to start from", win.models_dir, "PyTorch checkpoint (*.pt *.pth);;All files (*)"
        )
        if path:
            win._extra_start_ckpts = getattr(win, "_extra_start_ckpts", []) + [path]
            if win.start_mode.currentData() == "resume":
                win.start_mode.setCurrentIndex(1)
            self._refresh_start_options()
            win.start_ckpt.setCurrentIndex(win.start_ckpt.findData(path))

    def _on_start_ckpt_changed(self, *_):
        win = self.win
        mode = win.start_mode.currentData()
        path = win.start_ckpt.currentData()
        if mode == "scratch":
            win.start_info.setText("")
            return
        if not path:
            win.start_info.setText(
                "No suitable runs found in the models folder."
                + (" Runs trained before this version can be fine-tuned but not resumed." if mode == "resume" else "")
            )
            return
        run_dir = os.path.dirname(path)
        if mode == "finetune":
            win.start_info.setText(
                "A new run starts from these weights and trains on the data above. "
                "The architecture comes from the checkpoint; a lower learning rate "
                "(e.g. 5e-4) is usually better for fine-tuning."
            )
            return
        done = 0
        try:
            with open(os.path.join(run_dir, "training_log.csv")) as f:
                done = max(0, sum(1 for _ in f) - 1)
            with open(os.path.join(run_dir, "training_config.json"), encoding="utf-8") as f:
                planned = int(json.load(f).get("train", {}).get("epochs", done))
        except (OSError, ValueError):
            planned = done
        win.seg_epochs.setValue(max(planned, done + 1) if planned > done else done + 10)
        win.start_info.setText(
            f"{done} epoch(s) done. Training continues in the same folder with the run's own "
            "recordings, split and settings, up to the epoch count above (you can raise it)."
        )

    def start_training(self):
        win = self.win
        out_dir = win.models_edit.text().strip() or win.models_dir
        mode = win.start_mode.currentData()
        ckpt = win.start_ckpt.currentData() if mode != "scratch" else None
        if mode != "scratch" and not ckpt:
            QMessageBox.warning(win, "No checkpoint", "Choose a checkpoint to start from.")
            return
        meta = {
            "data_folders": self.train_folders(),
            "recursive": win.data_recursive.isChecked(),
            "dataset_filter": {
                "exclude_datasets": sorted(win._excluded_datasets),
                "exclude_names": sorted(win._excluded_names),
                "exclude_uids": sorted(getattr(win, "_excluded_uids", ())),
            },
        }
        if mode == "resume":
            run_dir = os.path.dirname(ckpt)
            try:
                with open(os.path.join(run_dir, "training_config.json"), encoding="utf-8") as f:
                    rcfg = json.load(f)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(win, "Cannot resume", f"Could not read the run settings:\n{exc}")
                return
            recs = [Recording.from_dict(d) for d in rcfg.get("recording_files", [])]
            missing = [r.name for r in recs if not all(os.path.isfile(p) for p in r.signal_paths)]
            if not recs or missing:
                QMessageBox.critical(
                    win,
                    "Cannot resume",
                    "The run's recordings could not be found" + (f": {', '.join(missing[:5])}" if missing else "."),
                )
                return
        else:
            scan_key = (tuple(self.train_folders()), win.data_recursive.isChecked())
            if getattr(win, "_last_scan", None) is not None and getattr(win, "_last_scan_key", None) == scan_key:
                raw_recs = list(win._last_scan.recordings)
            else:
                raw_recs = self._scan_training_data().recordings
            if not raw_recs:
                QMessageBox.warning(
                    win,
                    "No training data",
                    "No recordings with matching .ANA files were found in the listed folders. "
                    "Use 'Show matched files…' to see what was found.",
                )
                return
            recs = self.filter_recordings_in_memory(raw_recs)
            if not recs:
                QMessageBox.warning(
                    win,
                    "No training data",
                    "No recordings remain after applying the in-memory dataset/recording filter.",
                )
                return

        bad_fs = [r for r in recs if abs(float(getattr(r, "fs", 100.0) or 100.0) - 100.0) > 0.5]
        if bad_fs:
            sample = ", ".join(
                f"{r.name} ({float(getattr(r, 'fs', 100.0) or 100.0):g} Hz)" for r in bad_fs[:5]
            )
            more = f" (+{len(bad_fs) - 5} more)" if len(bad_fs) > 5 else ""
            QMessageBox.warning(
                win,
                "Sampling rate",
                f"Models expect 100 Hz recordings. Exclude non-100 Hz recordings or resample:\n{sample}{more}",
            )
            return

        os.makedirs(out_dir, exist_ok=True)
        name = win.run_name.text().strip() or "epg"
        kind = win.model_kind.currentData()
        if kind == "segmenter":
            from .segmenter import SegmenterConfig
            from .training import SegTrainConfig, train_segmenter

            cfg = SegTrainConfig(
                epochs=win.seg_epochs.value(),
                batch_size=win.seg_batch.value(),
                crop_sec=win.seg_crop.value() * 60,
                lr=win.seg_lr.value(),
                split_mode=win.seg_split.currentData(),
                val_fraction=win.seg_val.value(),
                patience=win.seg_patience.value(),
                rare_sampling=win.seg_rare.value(),
                seed=win.seg_seed.value(),
                model=asdict(SegmenterConfig(width=win.seg_width.currentData())),
                calibrate_full=win.seg_cal_full.isChecked(),
            )

            def job(task: TaskWorker):
                return train_segmenter(
                    recs,
                    cfg,
                    out_dir,
                    name,
                    progress=task.report,
                    should_stop=task.stopped,
                    on_epoch=task.epoch,
                    log=task.log,
                    on_batch=task.batch,
                    init_from=ckpt if mode == "finetune" else None,
                    resume_from=os.path.dirname(ckpt) if mode == "resume" else None,
                    meta=meta,
                )

            n_epochs = cfg.epochs
        else:
            cfg = disco.DiscoConfig(
                arch=win.disco_arch.currentData(),
                method=win.disco_method.currentData(),
                n_epochs=win.disco_epochs.value(),
                lr=win.disco_lr.value(),
                batch_size=win.disco_batch.value(),
                optimizer=win.disco_opt.currentText(),
                scale=win.disco_scale.isChecked(),
                outlier_filter=win.disco_outlier.isChecked(),
                scope=win.disco_scope.value(),
            )

            def job(task: TaskWorker):
                best = {"loss": float("inf"), "epoch": 0}

                def on_epoch(r):
                    if r["val_loss"] < best["loss"]:
                        best.update(loss=r["val_loss"], epoch=r["epoch"])
                    task.epoch(
                        {
                            "epoch": r["epoch"],
                            "train_loss": r["train_loss"],
                            "val_loss": r["val_loss"],
                            "best_epoch": best["epoch"],
                            "val_acc": r["val_acc"],
                        }
                    )

                return disco.train_disco_run(
                    recs,
                    cfg,
                    out_dir,
                    name,
                    progress=task.report,
                    should_stop=task.stopped,
                    on_epoch=on_epoch,
                    log=task.log,
                    on_batch=task.batch,
                    init_from=ckpt if mode == "finetune" else None,
                    meta=meta,
                )

            n_epochs = cfg.n_epochs

        win._train_history = []
        win.monitor.reset(n_epochs, f"{win.model_kind.currentText().split(' (')[0]} — preparing data…")
        verb = {"scratch": "Training", "finetune": "Fine-tuning", "resume": "Resuming"}[mode]
        win.log(f"{verb} {win.model_kind.currentText().split(' (')[0]} on {len(recs)} recordings…")
        w = TaskWorker(job, "train", win, keep_result_on_stop=True)
        w.batch_done.connect(win.monitor.add_batch)
        w.progress.connect(self._on_train_progress)
        w.message.connect(win.log)
        w.epoch_done.connect(self._on_train_epoch)
        w.done.connect(self._on_train_done)
        w.failed.connect(self._on_train_failed)
        w.cancelled.connect(self._on_train_cancelled)
        w.finished.connect(self._on_train_finished)
        win.btn_train.setEnabled(False)
        win.btn_stop_train.setEnabled(True)
        win._train_worker = w
        win._start_worker(w)

    @pyqtSlot(str, float)
    def _on_train_progress(self, msg: str, frac: float):
        win = self.win
        win.train_status.setText(msg)
        win.train_progress.setValue(int(frac * 1000))

    @pyqtSlot(str)
    def _on_train_failed(self, err: str):
        win = self.win
        win.train_status.setText("Training failed")
        QMessageBox.critical(win, "Training failed", err)

    @pyqtSlot()
    def _on_train_cancelled(self):
        self.win.train_status.setText("Training stopped")

    @pyqtSlot()
    def _on_train_finished(self):
        win = self.win
        win.btn_train.setEnabled(True)
        win.btn_stop_train.setEnabled(False)

    def stop_training(self):
        win = self.win
        w = getattr(win, "_train_worker", None)
        if w is not None and w.isRunning():
            w.stop()
            win.train_status.setText("Stopping after the current step…")

    @pyqtSlot(dict)
    def _on_train_epoch(self, row: dict):
        win = self.win
        win._train_history.append(row)
        if "val_overlap" in row:
            summary = (
                f"validation overlap {row['val_overlap'] * 100:.1f}%   ·   macro F1 {row['val_macro_f1'] * 100:.1f}%"
                f"   ·   event F1@0.5 {row['val_event_f1_50'] * 100:.1f}%"
            )
        else:
            summary = f"validation window accuracy {row.get('val_acc', 0) * 100:.1f}%"
        win.monitor.add_epoch(row["epoch"], row["train_loss"], row.get("val_loss"), row.get("best_epoch"), summary)

    @pyqtSlot(object)
    def _on_train_done(self, result):
        win = self.win
        path, summary = result
        win.train_progress.setValue(1000)
        stopped = getattr(win, "_train_worker", None) is not None and win._train_worker.stopped()
        vm = summary.get("val_metrics") or {}
        if vm:
            msg = (
                f"{'Stopped' if stopped else 'Done'} — best epoch {summary.get('best_epoch')}: "
                f"val overlap {vm.get('overlap_rate', 0) * 100:.1f}%, "
                f"macro F1 {vm.get('macro_f1', 0) * 100:.1f}%, event F1@50 {vm.get('event_f1_50', 0) * 100:.1f}%"
            )
        else:
            ts = summary.get("test_score", {})
            msg = f"Done — test windows: accuracy {ts.get('accuracy', '?')}%, macro F1 {ts.get('f1', '?')}%"
        win.train_status.setText(msg)
        win.log(msg + f"\nSaved to {summary.get('run_dir')}")
        self.refresh_models(select=path)
        self._refresh_start_options()

    # ---- prediction, thread-safe predictor cache, evaluation & feeding vars
    def refresh_models(self, select: Optional[str] = None):
        from .inference import list_runs

        win = self.win
        current = select or win.model_combo.currentData()
        extra = [
            win.model_combo.itemData(i)
            for i in range(win.model_combo.count())
            if win.model_combo.itemData(i) and win.model_combo.itemText(i).startswith("File: ")
        ]
        win.model_combo.blockSignals(True)
        win.model_combo.clear()
        win._model_infos = {}
        for info in list_runs(win.models_edit.text().strip() if hasattr(win, "models_edit") else win.models_dir):
            win.model_combo.addItem(info.title, info.path)
            win._model_infos[info.path] = info
        for p in extra:
            win.model_combo.addItem("File: " + os.path.basename(p), p)
        idx = win.model_combo.findData(current) if current else -1
        win.model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        win.model_combo.blockSignals(False)
        self._on_model_selected()
        win._update_enabled()

    def browse_checkpoint(self):
        win = self.win
        path, _ = QFileDialog.getOpenFileName(
            win, "Model checkpoint", win.models_dir, "PyTorch checkpoint (*.pt *.pth *.json);;All files (*)"
        )
        if path:
            win.model_combo.addItem("File: " + os.path.basename(path), path)
            win.model_combo.setCurrentIndex(win.model_combo.count() - 1)

    def _on_model_selected(self, *_):
        win = self.win
        path = win.model_combo.currentData()
        if not path:
            win.model_info.setText("No trained models found yet. Train one in the Train tab, or browse for a checkpoint.")
            win.decoder_box.setVisible(False)
            return
        info = getattr(win, "_model_infos", {}).get(path)
        if info is None:
            from .inference import peek_kind

            kind = peek_kind(path)
            short = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"
            win.model_info.setText(f"{short}\n{'Context segmenter' if kind == 'segmenter' else 'DiscoEPG model'}")
        else:
            kind = info.kind
            win.model_info.setText(info.details)
        win.decoder_box.setVisible(kind == "segmenter")
        if kind == "segmenter":
            self._reset_decoder_ui()

    def _reset_decoder_ui(self):
        win = self.win
        path = win.model_combo.currentData()
        dec = DecoderConfig()
        try:
            with open(os.path.join(os.path.dirname(path), "training_config.json"), encoding="utf-8") as f:
                d = json.load(f).get("decoder_config", {})
            dec = DecoderConfig(**{k: v for k, v in d.items() if k in DecoderConfig.__dataclass_fields__})
        except Exception:
            pass
        win.dec_enabled.setChecked(dec.enabled)
        win.dec_duration.setValue(dec.duration_scale)
        win.dec_prior.setValue(dec.prior_weight)
        win.dec_switch.setValue(dec.switch_penalty)

    def _decoder_from_ui(self) -> DecoderConfig:
        win = self.win
        return DecoderConfig(
            enabled=win.dec_enabled.isChecked(),
            duration_scale=win.dec_duration.value(),
            prior_weight=win.dec_prior.value(),
            switch_penalty=win.dec_switch.value(),
        )

    def get_predictor(self, path: str, device: Optional[str] = None):
        win = self.win
        with win._predictor_lock:
            pred = win._predictor_cache.get(path, device=device)
            win._predictor = pred
            win._predictor_path = os.path.normcase(os.path.abspath(path))
            return pred

    def predict_current(self):
        win = self.win
        path = win.model_combo.currentData()
        if not path or not win.has_signal():
            return
        voltage, t0 = win.v.copy(), win.t0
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

        w = TaskWorker(job, "predict", win)
        w._pred_voltage = voltage
        w._pred_t0 = t0
        w.progress.connect(self._on_pred_progress)
        w.done.connect(self._on_pred_current_done)
        w.failed.connect(self._on_pred_failed)
        w.cancelled.connect(self._on_pred_cancelled)
        win._pred_worker = w
        win._start_worker(w)

    @pyqtSlot(str, float)
    def _on_pred_progress(self, msg: str, frac: float):
        win = self.win
        win.pred_status.setText(msg)
        win.pred_progress.setValue(int(frac * 1000))

    @pyqtSlot(object)
    def _on_pred_current_done(self, result):
        w = self.sender()
        dense, label = result
        voltage = getattr(w, "_pred_voltage", self.win.v)
        t0 = getattr(w, "_pred_t0", self.win.t0)
        self._on_predicted(dense, label, voltage=voltage, t0=t0)

    @pyqtSlot(str)
    def _on_pred_failed(self, err: str):
        win = self.win
        win.pred_status.setText("Prediction failed")
        QMessageBox.critical(win, "Prediction failed", err)

    @pyqtSlot()
    def _on_pred_cancelled(self):
        self.win.pred_status.setText("Cancelled")

    def _merge_predictions(self, new: List[AnnotationPoint], lo: float, hi: float) -> List[AnnotationPoint]:
        keep = [p for p in self.win.pred if p.time_sec < lo - 1e-6 or p.time_sec > hi + 1e-6]
        merged = sorted(keep + list(new), key=lambda p: (p.time_sec, p.is_end))
        out: List[AnnotationPoint] = []
        for p in merged:
            if out and abs(out[-1].time_sec - p.time_sec) < 1e-6:
                if out[-1].is_end and not p.is_end:
                    out[-1] = p
                continue
            out.append(p)
        return out

    def _on_predicted(self, dense: np.ndarray, label: str, voltage: np.ndarray, t0: float):
        win = self.win
        new = dense_to_points(dense, voltage, fs=win.fs, t0=t0)
        win.pred = self._merge_predictions(new, t0, t0 + len(voltage) / win.fs)
        win.pred_dirty = True
        win.pred_label = label
        win.pred_progress.setValue(1000)
        n = len(win.pred) - 1
        msg = f"{n} transitions predicted"
        manual_dense = points_to_dense(win.manual, len(voltage), win.fs, t0)
        if (manual_dense >= 0).mean() > 0.5 and len(win.manual) > 2:
            m = evaluate(dense, manual_dense, fs=win.fs)
            msg += (
                f"\nAgreement with manual track: overlap {m['overlap_rate'] * 100:.1f}%, "
                f"macro F1 {m['macro_f1'] * 100:.1f}%, event F1@50 {m['event_f1_50'] * 100:.1f}%"
            )
        win.pred_status.setText(msg)
        win.log(f"[{label}] " + msg.replace("\n", " — "))
        if win.view_mode == "manual":
            win.mode_combo.setCurrentIndex(0)
        win.refresh_tracks()

    def predict_folder(self):
        win = self.win
        path = win.model_combo.currentData()
        if not path:
            return
        folder = QFileDialog.getExistingDirectory(
            win, "Folder of recordings to predict (subfolders included)", win.data_dir
        )
        if not folder:
            return
        recs = discover_recordings(folder, require_ana=False, recursive=True)
        if not recs:
            QMessageBox.information(win, "No recordings", "No EPG recordings were found in that folder.")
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
                dense = (
                    pred.predict_dense(v, sub, task.stopped, decoder=decoder)
                    if pred.kind == "segmenter"
                    else pred.predict_dense(v, sub, task.stopped)
                )
                pts = dense_to_points(dense, v, fs=rec.fs, t0=t0)
                stem = os.path.splitext(os.path.basename(rec.signal_paths[0]))[0]
                out = os.path.join(os.path.dirname(rec.signal_paths[0]), f"{stem}_pred.ANA")
                write_ana(out, pts, t0 + len(v) / rec.fs)
                task.log(f"Wrote {os.path.basename(out)} ({len(pts) - 1} transitions)")
                written.append(out)
            return written

        w = TaskWorker(job, "batch", win)
        w.progress.connect(self._on_pred_progress)
        w.message.connect(win.log)
        w.done.connect(self._on_batch_done)
        w.failed.connect(self._on_batch_failed)
        w.cancelled.connect(self._on_pred_cancelled)
        win._pred_worker = w
        win._start_worker(w)

    @pyqtSlot(object)
    def _on_batch_done(self, written):
        win = self.win
        win.pred_status.setText(f"Wrote {len(written)} predicted .ANA files")
        win.pred_progress.setValue(1000)

    @pyqtSlot(str)
    def _on_batch_failed(self, err: str):
        QMessageBox.critical(self.win, "Batch prediction failed", err)

    def cancel_prediction(self):
        win = self.win
        w = getattr(win, "_pred_worker", None)
        if w is not None and w.isRunning():
            w.stop()
            win.pred_status.setText("Cancelling…")

    def filtered_recordings_for_eval(self, recordings: Sequence[Recording]) -> List[Recording]:
        win = self.win
        if hasattr(win, "eval_use_filter") and win.eval_use_filter.isChecked():
            return self.filter_recordings_in_memory(recordings)
        return list(recordings)

    def open_evaluation(self):
        from .evaluation import EvaluationDialog

        win = self.win
        flt = self.get_dataset_filter() if getattr(win, "eval_use_filter", None) and win.eval_use_filter.isChecked() else None
        dlg = EvaluationDialog(win, dataset_filter=flt)
        dlg.exec()

    def evaluate_selected_dataset(
        self,
        model_path: str,
        recordings: Sequence[Recording],
        *,
        fs: Optional[float] = None,
    ) -> dict:
        from .evaluation import evaluate_dataset

        recs = self.filtered_recordings_for_eval(recordings)
        pred = self.get_predictor(model_path)
        return evaluate_dataset(recs, pred, fs=fs)

    def _build_feeding_sources(self, AnnotationSource) -> list:
        win = self.win
        if win.hour_paths or win.file_path:
            base_path = win.hour_paths[0] if win.hour_paths else win.file_path
            rec_name = os.path.splitext(os.path.basename(base_path))[0]
        elif win.ana_path:
            rec_name = os.path.splitext(os.path.basename(win.ana_path))[0]
        else:
            rec_name = "Current recording"

        fs = float(win.fs or 100.0)
        sources = []
        if win.manual and (win.ana_path or win.dirty or len(win.manual) > 1):
            m_src = win.ana_path or win.file_path
            m_ds = os.path.basename(os.path.dirname(m_src)) or None if m_src else None
            sources.append(
                AnnotationSource(
                    name=f"{rec_name} (Manual)",
                    points=[p.copy() for p in win.manual],
                    source_path=win.ana_path or None,
                    fs=fs,
                    dataset=m_ds,
                )
            )
        return sources

    def _feeding_default_roots(self) -> List[str]:
        win = self.win
        candidates: List[str] = []
        if win.file_path:
            candidates.append(os.path.dirname(win.file_path))
        candidates.extend(self.train_folders())
        if win.data_dir:
            candidates.append(win.data_dir)
        out: List[str] = []
        seen: Set[str] = set()
        for c in candidates:
            if not c:
                continue
            norm = os.path.normcase(os.path.abspath(c))
            if norm in seen:
                continue
            seen.add(norm)
            out.append(c)
        return out

    def open_feeding_variables(self):
        win = self.win
        try:
            from .feeding_dialog import FeedingVariablesDialog
            from .feeding_vars import AnnotationSource
        except ImportError as exc:
            win.log(f"Feeding Variables module unavailable: {exc}")
            win.statusBar().showMessage("Feeding Variables module is not available yet.", 5000)
            QMessageBox.information(
                win,
                "Feeding Variables",
                "The Feeding Variables module (epg_studio.feeding_dialog / feeding_vars) "
                f"is not available yet.\n\nDetails: {exc}",
            )
            return

        sources = self._build_feeding_sources(AnnotationSource)
        roots = self._feeding_default_roots()
        dlg = FeedingVariablesDialog(win, available_sources=sources, default_roots=roots)
        dlg.exec()
