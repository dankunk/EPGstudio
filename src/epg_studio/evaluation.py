"""Evaluation dialog: score a model against manual annotations."""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import theme
from .epg_io import class_colors, CLASS_NAMES, NUM_CLASSES, Recording, discover_recordings, hour_number, points_to_dense, runs
from .metrics import evaluate
from .widgets import SegmentBand
from .workers import TaskWorker


def _card(title: str):
    f = QFrame()
    theme.set_role(f, "card")
    v = QVBoxLayout(f)
    v.setContentsMargins(12, 8, 12, 8)
    t = QLabel(title)
    theme.set_role(t, "muted")
    val = QLabel("–")
    theme.set_role(val, "metric")
    v.addWidget(t)
    v.addWidget(val)
    return f, val


class EvaluationDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Evaluate model")
        self.resize(1100, 760)
        self.metrics: Optional[Dict[str, Any]] = None
        self.per_rec: List[dict] = []
        self.worker: Optional[TaskWorker] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(QLabel("Model"))
        self.model_combo = QComboBox()
        for i in range(main.model_combo.count()):
            self.model_combo.addItem(main.model_combo.itemText(i), main.model_combo.itemData(i))
        self.model_combo.setCurrentIndex(main.model_combo.currentIndex())
        self.model_combo.currentIndexChanged.connect(self._sync_targets)
        top.addWidget(self.model_combo, 2)
        top.addWidget(QLabel("Data"))
        self.target = QComboBox()
        top.addWidget(self.target, 2)
        self.run_btn = QPushButton("Run evaluation")
        theme.set_role(self.run_btn, "primary")
        self.run_btn.clicked.connect(self.run)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export)
        top.addWidget(self.run_btn)
        top.addWidget(self.export_btn)
        lay.addLayout(top)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.status = QLabel("Predictions use the decoding settings from the Predict tab.")
        theme.set_role(self.status, "muted")
        lay.addWidget(self.progress)
        lay.addWidget(self.status)

        cards = QGridLayout()
        self.card_vals = {}
        for i, (key, title) in enumerate([("overlap_rate", "Overlap rate"), ("macro_f1", "Macro F1"),
                                          ("cohen_kappa", "Cohen's κ"), ("event_f1_50", "Event F1 @ IoU 0.5"),
                                          ("boundary_mae_sec", "Boundary error (s)"), ("grammar_compliance", "Valid transitions")]):
            f, val = _card(title)
            self.card_vals[key] = val
            cards.addWidget(f, 0, i)
        lay.addLayout(cards)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        lay.addWidget(self.tabs, 1)

        self.class_table = QTableWidget(NUM_CLASSES, 9)
        self.class_table.setHorizontalHeaderLabels(["Waveform", "F1", "Precision", "Recall", "IoU", "Event F1@0.5",
                                                    "Boundary (s)", "Bouts true / pred", "Hours true / pred"])
        self.class_table.verticalHeader().setVisible(False)
        self.class_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.class_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.class_table, "Per waveform")

        self.cm_table = QTableWidget(NUM_CLASSES, NUM_CLASSES)
        self.cm_table.setHorizontalHeaderLabels([f"→ {n}" for n in CLASS_NAMES])
        self.cm_table.setVerticalHeaderLabels(list(CLASS_NAMES))
        self.cm_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cm_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cm_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        cm_box = QWidget()
        cv = QVBoxLayout(cm_box)
        cv.setContentsMargins(0, 6, 0, 0)
        lbl = QLabel("Rows: manual annotation. Columns: prediction. Cells show row percentages.")
        theme.set_role(lbl, "muted")
        cv.addWidget(lbl)
        cv.addWidget(self.cm_table)
        self.tabs.addTab(cm_box, "Confusion matrix")

        rec_box = QWidget()
        rv = QVBoxLayout(rec_box)
        rv.setContentsMargins(0, 6, 0, 0)
        rr = QHBoxLayout()
        rr.addWidget(QLabel("Recording"))
        self.rec_combo = QComboBox()
        self.rec_combo.currentIndexChanged.connect(self._draw_ethogram)
        rr.addWidget(self.rec_combo, 1)
        rv.addLayout(rr)
        self.etho = pg.PlotWidget()
        theme.style_plot(self.etho)
        self.etho.setMouseEnabled(x=True, y=False)
        self.etho.setYRange(0, 1, padding=0)
        self.etho.getPlotItem().getAxis("left").setTicks([[(0.25, "Predicted"), (0.75, "Manual")]])
        self.etho.getPlotItem().showGrid(x=True, y=False, alpha=0.15)
        self.etho.setLabel("bottom", "Time (s)")
        self.band_gt = SegmentBand((0.55, 0.95), alpha=255)
        self.band_pr = SegmentBand((0.05, 0.45), alpha=255)
        self.etho.addItem(self.band_gt, ignoreBounds=True)
        self.etho.addItem(self.band_pr, ignoreBounds=True)
        rv.addWidget(self.etho, 1)
        legend = QHBoxLayout()
        for name, col in zip(CLASS_NAMES, class_colors()):
            sw = QLabel(f"<span style='color:{col}'>■</span> {name}")
            legend.addWidget(sw)
        legend.addStretch(1)
        rv.addLayout(legend)
        self.tabs.addTab(rec_box, "Recordings")
        self._sync_targets()

    # ------------------------------------------------------------------
    def _run_config(self) -> dict:
        path = self.model_combo.currentData()
        try:
            with open(os.path.join(os.path.dirname(path), "training_config.json"), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _sync_targets(self):
        self.target.clear()
        if self.main.has_signal():
            self.target.addItem("Current recording (manual track)", "current")
        cfg = self._run_config()
        val_names = cfg.get("val_units", [])
        if cfg.get("architecture") == "segmenter" and cfg.get("train", {}).get("split_mode") == "recording" and val_names:
            self.target.addItem(f"Held-out validation recordings ({len(val_names)})", "val")
        self.target.addItem("Folder of annotated recordings…", "folder")

    def _recordings_for_target(self, mode: str) -> Optional[List[Recording]]:
        if mode == "folder":
            folders = self.main.train_folders()
            folder = QFileDialog.getExistingDirectory(self, "Folder of annotated recordings (subfolders included)",
                                                      folders[0] if folders else self.main.data_dir)
            return discover_recordings(folder, recursive=True) if folder else None
        cfg = self._run_config()
        files = [Recording.from_dict(d) for d in cfg.get("recording_files", [])]
        ids = set(cfg.get("val_ids", []))
        if files and ids:
            return [r for r in files if r.uid in ids and all(os.path.isfile(p) for p in r.signal_paths)]
        names = set(cfg.get("val_units", []))          # runs from older versions
        return [r for r in discover_recordings(cfg.get("data_dir", "")) if r.name in names]

    def run(self):
        path = self.model_combo.currentData()
        if not path:
            QMessageBox.information(self, "No model", "Train or select a model first.")
            return
        mode = self.target.currentData()
        decoder = self.main._decoder_from_ui()
        if mode == "current":
            items = [("Current recording", self.main.v.copy(), list(self.main.manual), self.main.t0)]
            recs = None
        else:
            recs = self._recordings_for_target(mode)
            if recs is None:
                return
            if not recs:
                QMessageBox.information(self, "No recordings", "No annotated recordings were found.")
                return
            items = None

        def job(task: TaskWorker):
            from .inference import load_predictor
            pred = load_predictor(path)
            work = items
            if work is None:
                work = []
                for r in recs:
                    hn = hour_number(r.signal_paths[0])
                    work.append((r.name, r, None, (hn - 1) * 3600.0 if hn else 0.0))
            preds, tgts, per = [], [], []
            for i, (name, src, pts, t0) in enumerate(work):
                if task.stopped():
                    raise InterruptedError
                task.report(f"{name} ({i + 1}/{len(work)})", i / len(work))
                if isinstance(src, Recording):
                    v = src.load_signal()
                    pts = src.load_ana().points
                else:
                    v = src
                sub = lambda f, i=i: task.report(f"{name} ({i + 1}/{len(work)})", (i + f) / len(work))
                dense = (pred.predict_dense(v, sub, task.stopped, decoder=decoder) if pred.kind == "segmenter"
                         else pred.predict_dense(v, sub, task.stopped))
                gt = points_to_dense(pts, len(v), 100, t0)
                m = evaluate(dense, gt, fs=100)
                per.append({"name": name, "overlap": m["overlap_rate"], "macro_f1": m["macro_f1"],
                            "gt": gt[::100].copy(), "pred": dense[::100].copy(), "t0": t0})
                preds.append(dense); tgts.append(gt)
            allm = evaluate(np.concatenate(preds), np.concatenate(tgts), fs=100)
            return allm, per

        self.run_btn.setEnabled(False)
        self.worker = TaskWorker(job, "evaluate", self)
        self.worker.progress.connect(lambda m, f: (self.status.setText(m), self.progress.setValue(int(f * 1000))))
        self.worker.done.connect(self._show)
        self.worker.failed.connect(lambda e: QMessageBox.critical(self, "Evaluation failed", e))
        self.worker.finished.connect(lambda: self.run_btn.setEnabled(True))
        self.worker.start()

    def _show(self, result):
        m, per = result
        self.metrics, self.per_rec = m, per
        self.progress.setValue(1000)
        self.status.setText(f"{len(per)} recording(s), {m['n_samples'] / 100 / 3600:.2f} h of labelled signal. "
                            "Samples without a model class (e.g. E1e) are excluded.")
        self.export_btn.setEnabled(True)
        fmt = {"overlap_rate": lambda x: f"{x * 100:.1f}%", "macro_f1": lambda x: f"{x * 100:.1f}%",
               "cohen_kappa": lambda x: f"{x:.3f}", "event_f1_50": lambda x: f"{x * 100:.1f}%",
               "boundary_mae_sec": lambda x: "–" if not np.isfinite(x) else f"{x:.2f}",
               "grammar_compliance": lambda x: f"{x * 100:.1f}%"}
        for k, lbl in self.card_vals.items():
            lbl.setText(fmt[k](m[k]))

        for c in range(NUM_CLASSES):
            name = QTableWidgetItem(CLASS_NAMES[c])
            name.setBackground(QBrush(QColor(class_colors()[c])))
            name.setForeground(QBrush(QColor("#101010")))
            self.class_table.setItem(c, 0, name)
            bm = m["boundary_mae_per_class"][c]
            vals = [f"{m['f1_per_class'][c] * 100:.1f}%", f"{m['precision_per_class'][c] * 100:.1f}%",
                    f"{m['recall_per_class'][c] * 100:.1f}%", f"{m['iou_per_class'][c] * 100:.1f}%",
                    f"{m['event_f1_50_per_class'][c] * 100:.1f}%", "–" if not np.isfinite(bm) else f"{bm:.2f}",
                    f"{m['gt_bout_counts'][c]} / {m['pred_bout_counts'][c]}",
                    f"{m['gt_durations_sec'][c] / 3600:.2f} / {m['pred_durations_sec'][c] / 3600:.2f}"]
            for j, v in enumerate(vals, start=1):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.class_table.setItem(c, j, it)

        cm = m["confusion_matrix"]
        rows = np.maximum(cm.sum(1, keepdims=True), 1)
        for r in range(NUM_CLASSES):
            for c in range(NUM_CLASSES):
                pct = cm[r, c] / rows[r, 0] * 100
                it = QTableWidgetItem(f"{pct:.1f}%" if cm[r].sum() else "")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setToolTip(f"{cm[r, c]:,} samples")
                if cm[r].sum():
                    base = QColor(theme.SUCCESS) if r == c else QColor(theme.DANGER)
                    base.setAlpha(int(np.clip(pct * 2.2, 0, 200)) if (r == c or pct >= 1) else 0)
                    it.setBackground(QBrush(base))
                self.cm_table.setItem(r, c, it)

        self.rec_combo.blockSignals(True)
        self.rec_combo.clear()
        for p in per:
            self.rec_combo.addItem(f"{p['name']} — overlap {p['overlap'] * 100:.1f}%, macro F1 {p['macro_f1'] * 100:.1f}%")
        self.rec_combo.blockSignals(False)
        self._draw_ethogram()

    def _draw_ethogram(self):
        i = self.rec_combo.currentIndex()
        if not (0 <= i < len(self.per_rec)):
            return
        p = self.per_rec[i]
        for band, arr in ((self.band_gt, p["gt"]), (self.band_pr, p["pred"])):
            segs = [r for r in runs(arr) if r[0] >= 0]
            band.set_segments(np.array([p["t0"] + s for _, s, _ in segs], float),
                              np.array([p["t0"] + e for _, _, e in segs], float),
                              [QColor(class_colors()[k]) for k, _, _ in segs])
        self.etho.setXRange(p["t0"], p["t0"] + len(p["gt"]), padding=0.01)
        self.etho.setLimits(xMin=p["t0"], xMax=p["t0"] + len(p["gt"]))

    def export(self):
        if not self.metrics:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export evaluation", "epg_evaluation.csv", "CSV (*.csv)")
        if not path:
            return
        m = self.metrics
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["waveform", "f1", "precision", "recall", "iou", "event_f1_25", "event_f1_50",
                        "boundary_mae_sec", "bouts_true", "bouts_pred", "seconds_true", "seconds_pred"])
            for c in range(NUM_CLASSES):
                bm = m["boundary_mae_per_class"][c]
                w.writerow([CLASS_NAMES[c], *(round(float(m[k][c]), 4) for k in
                            ("f1_per_class", "precision_per_class", "recall_per_class", "iou_per_class",
                             "event_f1_25_per_class", "event_f1_50_per_class")),
                            "" if not np.isfinite(bm) else round(float(bm), 3),
                            int(m["gt_bout_counts"][c]), int(m["pred_bout_counts"][c]),
                            round(float(m["gt_durations_sec"][c]), 1), round(float(m["pred_durations_sec"][c]), 1)])
            w.writerow([])
            for k in ("overlap_rate", "macro_f1", "mean_iou", "cohen_kappa", "event_f1_25", "event_f1_50",
                      "boundary_mae_sec", "grammar_compliance"):
                w.writerow([k, round(float(m[k]), 4)])
            w.writerow([])
            w.writerow(["recording", "overlap_rate", "macro_f1"])
            for p in self.per_rec:
                w.writerow([p["name"], round(p["overlap"], 4), round(p["macro_f1"], 4)])

    def reject(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(10000)
        super().reject()
