"""Headless PyQt6 UI tests for EPG Studio layout, column sizing, editing, and dialogs."""
from __future__ import annotations

import gc
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QApplication

from epg_studio import theme
from epg_studio.app import EPGStudio, load_app_icon
from epg_studio.dataset_dialog import DatasetReportDialog
from epg_studio.epg_io import AnnotationPoint, DiscoveryReport, check_rules, read_ana
from epg_studio.evaluation import EvaluationDialog
from epg_studio.feeding_dialog import FeedingVariablesDialog
from epg_studio.feeding_vars import AnnotationSource
from epg_studio.settings_dialog import WaveformSettingsDialog
from epg_studio.spectrogram_dialog import SpectrogramPowerDialog


_APP: QApplication | None = None


def _get_app() -> QApplication:
    global _APP
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication(sys.argv[:1])
    _APP = inst
    return inst


def _clipped_headers(tbl) -> list[tuple[int, str, int, int]]:
    hh = tbl.horizontalHeader()
    fm = hh.fontMetrics()
    clipped = []
    for c in range(tbl.model().columnCount()):
        if tbl.isColumnHidden(c):
            continue
        hdr = str(tbl.model().headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole) or "")
        need = fm.horizontalAdvance(hdr) + 10
        got = tbl.columnWidth(c)
        if got < need:
            clipped.append((c, hdr, got, need))
    return clipped


class TestEPGStudioUI(unittest.TestCase):
    def setUp(self):
        self.app = _get_app()
        theme.apply_theme(self.app, "dark")
        self._tmp = tempfile.TemporaryDirectory()
        self._ini = os.path.join(self._tmp.name, "test_settings.ini")
        self._patcher = patch(
            "epg_studio.app.QSettings",
            side_effect=lambda *a, **kw: QSettings(self._ini, QSettings.Format.IniFormat),
        )
        self._patcher.start()
        self.win = EPGStudio()
        self.win.resize(1100, 680)
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        try:
            self.win.dirty = False
            self.win.pred_dirty = False
            self.win.close()
            self.win.deleteLater()
            self.app.processEvents()
            gc.collect()
        finally:
            self._patcher.stop()
            self._tmp.cleanup()

    def _load_synthetic_recording(self):
        win = self.win
        win.t0, win.t_end, win.fs = 0.0, 28800.0, 100.0
        win.t = np.arange(2000, dtype=np.float64) / 100.0
        win.v = np.sin(win.t).astype(np.float32)
        win.manual = [
            AnnotationPoint(1, 0.0, 0.0),
            AnnotationPoint(2, 123.45, 0.1),
            AnnotationPoint(8, 12456.78, -0.2),
            AnnotationPoint(2, 24567.89, 0.05),
            AnnotationPoint(12, 28800.0, 0.0),
        ]
        win.pred = [
            AnnotationPoint(1, 0.0, 0.0),
            AnnotationPoint(2, 125.00, 0.1),
            AnnotationPoint(8, 12458.00, -0.2),
            AnnotationPoint(12, 28800.0, 0.0),
        ]
        win.refresh_tracks()
        self.app.processEvents()

    def test_startup_hides_unused_comparison_columns_and_no_clip(self):
        # App and window icon loaded cleanly
        self.assertFalse(load_app_icon().isNull())
        self.assertFalse(self.win.windowIcon().isNull())
        # On startup with empty manual & pred tracks, Pred (4) and delta-t (5) are hidden
        self.assertTrue(self.win.table.isColumnHidden(4))
        self.assertTrue(self.win.table.isColumnHidden(5))
        self.assertTrue(self.win.pred_table.isColumnHidden(6))
        self.assertEqual(_clipped_headers(self.win.table), [])
        self.assertEqual(_clipped_headers(self.win.pred_table), [])

    def test_annotate_columns_never_clipped_across_dock_widths_and_themes(self):
        self._load_synthetic_recording()
        for mode in ("dark", "light"):
            self.win.set_theme(mode)
            self.app.processEvents()
            for dock_w in (330, 400, 560):
                self.win.resizeDocks([self.win.dock], [dock_w], Qt.Orientation.Horizontal)
                self.app.processEvents()
                self.assertEqual(_clipped_headers(self.win.table), [], f"Manual clipped ({mode}, dock={dock_w})")
                self.win.ann_tabs.setCurrentIndex(1)
                self.app.processEvents()
                self.assertEqual(_clipped_headers(self.win.pred_table), [], f"Pred clipped ({mode}, dock={dock_w})")
                self.win.ann_tabs.setCurrentIndex(0)
                self.app.processEvents()

    def test_marker_insert_undo_redo_and_copy_predictions(self):
        self._load_synthetic_recording()
        n_before = len(self.win.manual)
        self.win.set_cursor(200.0)
        self.win.insert_marker(4)
        self.assertEqual(len(self.win.manual), n_before + 1)
        self.win.undo()
        self.assertEqual(len(self.win.manual), n_before)
        self.win.redo()
        self.assertEqual(len(self.win.manual), n_before + 1)

        self.win.copy_predictions_to_manual(window_only=False)
        self.app.processEvents()
        self.assertTrue(any(p.code == 8 for p in self.win.manual))

    def test_end_marker_controls_edit_save_and_undo(self):
        self._load_synthetic_recording()
        win = self.win
        # Unified 4x3 waveform button grid includes F12 End and Trace end; Zoom X Full button is removed
        self.assertFalse(hasattr(win, "btn_zoom_x_full"))
        self.assertEqual(win.wave_grid.count(), 12)
        self.assertEqual(win.wave_grid.rowCount(), 3)
        self.assertEqual(win.wave_grid.columnCount(), 4)
        self.assertIsNotNone(win.btn_end)
        self.assertIn("F12", win.btn_end.text())
        self.assertIn("End", win.btn_end.text())
        self.assertTrue(any(a.shortcut().toString() == "F12" for a in win._wave_actions))

        # Start with annotations lacking an end marker
        win.manual = [
            AnnotationPoint(1, 0.0, 0.0),
            AnnotationPoint(2, 123.45, 0.1),
            AnnotationPoint(1, 1000.0, 0.0),
        ]
        win.refresh_tracks()
        self.assertTrue(any("No end marker" in v.message for v in check_rules(win.manual)))

        # Place End (default code 12) early at cursor (14400 s) via unified End button
        win.set_cursor(14400.0)
        win.btn_end.click()
        self.app.processEvents()
        self.assertTrue(win.manual[-1].is_end)
        self.assertEqual(win.manual[-1].code, 12)
        self.assertAlmostEqual(win.manual[-1].time_sec, 14400.0, places=2)
        self.assertEqual(win.ana_end_code, 12)
        self.assertEqual(check_rules(win.manual), [])
        self.assertAlmostEqual(win._end_time(), 14400.0, places=2)

        # Switching End code 12 -> 99 via table edit works
        end_row = len(win.manual) - 1
        self.assertTrue(win._on_table_edit(end_row, 1, 99))
        self.app.processEvents()
        self.assertEqual(win.manual[-1].code, 99)
        self.assertEqual(win.ana_end_code, 99)

        # Saving respects the explicit early End (99) timestamp rather than overwriting with t_end
        out_ana = os.path.join(self._tmp.name, "early_end.ANA")
        win.ana_path = out_ana
        self.assertTrue(win.save_ana(ask=False))
        saved = read_ana(out_ana)
        self.assertEqual(saved.end_code, 99)
        self.assertEqual(saved.points[-1].code, 99)
        self.assertAlmostEqual(saved.points[-1].time_sec, 14400.0, places=2)

        # Placing a regular waveform past the End marker is blocked
        win.set_cursor(15000.0)
        n_before = len(win.manual)
        win.insert_marker(2)
        self.assertEqual(len(win.manual), n_before)

        # Moving End marker to trace end via unified Trace end button + undo/redo
        win.btn_end_trace.click()
        self.app.processEvents()
        self.assertAlmostEqual(win.manual[-1].time_sec, 28800.0, places=2)
        self.assertEqual(win.manual[-1].code, 99)

        win.undo()
        self.assertAlmostEqual(win.manual[-1].time_sec, 14400.0, places=2)
        win.redo()
        self.assertAlmostEqual(win.manual[-1].time_sec, 28800.0, places=2)

        # Deleting selected End marker and undoing
        win._select_manual_at(28800.0)
        win.delete_selected()
        self.assertFalse(any(p.is_end for p in win.manual))
        win.undo()
        self.assertTrue(win.manual[-1].is_end)

        # WaveformSettingsDialog allows customizing End code to 99 and locks its training label
        ws = WaveformSettingsDialog(win, win._reserved_keys())
        end_r = next(r for r in range(ws.table.rowCount()) if ws.table.cellWidget(r, 0).value() == 12)
        self.assertFalse(ws.table.cellWidget(end_r, 6).isEnabled())
        ws.table.cellWidget(end_r, 0).setValue(99)
        self.assertFalse(ws.table.cellWidget(end_r, 6).isEnabled())
        self.assertIsNone(ws.validate())
        self.assertTrue(any(w.code == 99 and w.key == "F12" for w in ws.result_defs))
        ws.close()
        ws.deleteLater()

    def test_open_recording_stitches_more_than_8_hourly_files(self):
        rec_dir = os.path.join(self._tmp.name, "ten_hours")
        os.makedirs(rec_dir, exist_ok=True)
        for h in range(1, 11):
            p = os.path.join(rec_dir, f"rec10.D{h:02d}")
            header = b"EPG: 01-01-2026 08:00:00/rec.time=10.00/smpl.frq= 100.000Hz\r\nnotes\r\n\r\n"
            samples = np.full(1000, float(h) * 0.1, dtype="<f4")
            with open(p, "wb") as f:
                f.write(header + samples.tobytes())

        worker = self.win.open_recording(os.path.join(rec_dir, "rec10.D01"))
        self.assertTrue(worker.wait(5000))
        self.app.processEvents()
        self.assertEqual(len(self.win.hour_paths), 10)
        self.assertEqual(len(self.win.v), 10000)
        self.assertAlmostEqual(self.win.t_end, 100.0, places=2)
        self.assertIn("10 hourly files", self.win.status_file.text())
        self.assertIn("rec10.D10", self.win.status_file.toolTip())

    def test_dialogs_open_and_size_columns_cleanly(self):
        self._load_synthetic_recording()

        # EvaluationDialog: should not list unreachable held-out validation recordings for bundled model
        ed = EvaluationDialog(self.win)
        ed.show()
        self.app.processEvents()
        targets = [ed.target.itemText(i) for i in range(ed.target.count())]
        self.assertTrue(any("Current recording" in t for t in targets))
        self.assertTrue(any("Folder of annotated recordings" in t for t in targets))
        self.assertFalse(any("Held-out validation" in t for t in targets))
        hh = ed.class_table.horizontalHeader()
        fm = hh.fontMetrics()
        for c in range(ed.class_table.columnCount()):
            hdr = ed.class_table.horizontalHeaderItem(c).text()
            self.assertGreaterEqual(ed.class_table.columnWidth(c), fm.horizontalAdvance(hdr) + 10)
        ed.close()
        ed.deleteLater()

        # FeedingVariablesDialog: Wide view headers past col 14 should not be clipped
        src = AnnotationSource(name="synthetic", points=list(self.win.manual), fs=100.0)
        fd = FeedingVariablesDialog(self.win, available_sources=[src])
        fd.show()
        self.app.processEvents()
        fd.compute()
        self.app.processEvents()
        rfm = fd.result_table.horizontalHeader().fontMetrics()
        for c in range(min(30, fd.table_model.columnCount())):
            hdr = str(fd.table_model.headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole))
            self.assertGreaterEqual(fd.result_table.columnWidth(c), min(220, rfm.horizontalAdvance(hdr) + 10))
        fd.close()
        fd.deleteLater()

        # SpectrogramPowerDialog, WaveformSettingsDialog, DatasetReportDialog
        sp = SpectrogramPowerDialog(self.win)
        sp.show()
        self.app.processEvents()
        sp.shutdown()
        sp.close()
        sp.deleteLater()

        ws = WaveformSettingsDialog(self.win, self.win._reserved_keys())
        self.assertIsNone(ws.validate())
        ws.close()
        ws.deleteLater()

        dr = DatasetReportDialog(self.win, DiscoveryReport([], [], [], 0), [], True)
        dr.close()
        dr.deleteLater()
        self.app.processEvents()


def tearDownModule():
    global _APP
    if _APP is not None:
        _APP.processEvents()
        _APP.quit()
        _APP = None
        gc.collect()


if __name__ == "__main__":
    unittest.main()
