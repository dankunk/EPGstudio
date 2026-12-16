"""Evaluation dialog: score a model against manual annotations."""
from __future__ import annotations

import csv
import inspect
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import theme
from .epg_io import CLASS_NAMES, GRAMMAR, NUM_CLASSES, Recording, discover_recordings, get_class_colors, hour_number, points_to_dense, runs
from .metrics import _boundary_errors, _event_f1_counts, build_metrics_dict, evaluate
from .widgets import SegmentBand
from .workers import TaskWorker


class RecordingMetricsAccumulator:
    """Accumulates per-recording metrics without cross-recording bout/transition leakage."""

    def __init__(self, K: int = NUM_CLASSES):
        self.K = int(K)
        self.cm_samples = np.zeros((self.K, self.K), dtype=np.int64)
        self.cm_sec = np.zeros((self.K, self.K), dtype=np.float64)
        self.gt_counts = np.zeros(self.K, dtype=np.int64)
        self.pred_counts = np.zeros(self.K, dtype=np.int64)
        self.tp25 = np.zeros(self.K, dtype=np.int64)
        self.fp25 = np.zeros(self.K, dtype=np.int64)
        self.fn25 = np.zeros(self.K, dtype=np.int64)
        self.present25 = np.zeros(self.K, dtype=bool)
        self.tp50 = np.zeros(self.K, dtype=np.int64)
        self.fp50 = np.zeros(self.K, dtype=np.int64)
        self.fn50 = np.zeros(self.K, dtype=np.int64)
        self.present50 = np.zeros(self.K, dtype=bool)
        self.b_errs: List[List[np.ndarray]] = [[] for _ in range(self.K)]
        self.valid_trans = 0
        self.total_trans = 0
        self.fs_values: List[float] = []
        self.n_recordings = 0

    def add(self, preds: np.ndarray, targets: np.ndarray, fs: float = 100.0) -> Dict[str, Any]:
        rec_fs = float(fs) if fs and fs > 0 else 100.0
        p = np.asarray(preds, dtype=np.int64).ravel()
        t = np.asarray(targets, dtype=np.int64).ravel()
        n = min(len(p), len(t))
        p, t = p[:n], t[:n]

        valid = (t >= 0) & (p >= 0)
        pv, tv = p[valid], t[valid]
        cm = np.bincount(tv * self.K + pv, minlength=self.K * self.K).reshape(self.K, self.K).astype(np.int64)
        self.cm_samples += cm
        self.cm_sec += cm.astype(np.float64) / rec_fs

        gt_b = [r for r in runs(t) if r[0] >= 0]
        p_masked = np.where(t >= 0, p, -1)
        pr_b = [r for r in runs(p_masked) if r[0] >= 0]

        gt_c = np.bincount([b[0] for b in gt_b], minlength=self.K)[:self.K]
        pr_c = np.bincount([b[0] for b in pr_b], minlength=self.K)[:self.K]
        self.gt_counts += gt_c
        self.pred_counts += pr_c

        tp25, fp25, fn25, p25 = _event_f1_counts(gt_b, pr_b, 0.25, self.K)
        tp50, fp50, fn50, p50 = _event_f1_counts(gt_b, pr_b, 0.50, self.K)
        self.tp25 += tp25; self.fp25 += fp25; self.fn25 += fn25; self.present25 |= p25
        self.tp50 += tp50; self.fp50 += fp50; self.fn50 += fn50; self.present50 |= p50

        errs = _boundary_errors(gt_b, pr_b, rec_fs, self.K)
        for c in range(self.K):
            if len(errs[c]):
                self.b_errs[c].append(errs[c])

        trans = [(a[0], b[0]) for a, b in zip(pr_b[:-1], pr_b[1:]) if a[2] == b[1]]
        self.valid_trans += sum(int(GRAMMAR[a, b]) for a, b in trans)
        self.total_trans += len(trans)
        self.fs_values.append(rec_fs)
        self.n_recordings += 1

        ev25_c = np.where(2 * tp25 + fp25 + fn25 > 0, 2.0 * tp25 / np.maximum(1, 2 * tp25 + fp25 + fn25), 0.0)
        ev50_c = np.where(2 * tp50 + fp50 + fn50 > 0, 2.0 * tp50 / np.maximum(1, 2 * tp50 + fp50 + fn50), 0.0)
        bmae_c = np.array([float(e.mean()) if len(e) else np.nan for e in errs], dtype=np.float64)
        non_empty = [e for e in errs if len(e)]
        bmae = float(np.mean(np.concatenate(non_empty))) if non_empty else float("nan")
        grammar = float(sum(int(GRAMMAR[a, b]) for a, b in trans) / len(trans)) if trans else 1.0
        return build_metrics_dict(
            cm_samples=cm,
            cm_sec=cm.astype(np.float64) / rec_fs,
            gt_counts=gt_c,
            pred_counts=pr_c,
            ev25_c=ev25_c,
            ev25_present=p25,
            ev50_c=ev50_c,
            ev50_present=p50,
            bmae=bmae,
            bmae_c=bmae_c,
            grammar=grammar,
            K=self.K,
        )

    def finalize(self) -> Dict[str, Any]:
        d25 = 2 * self.tp25 + self.fp25 + self.fn25
        d50 = 2 * self.tp50 + self.fp50 + self.fn50
        ev25_c = np.where(d25 > 0, 2.0 * self.tp25 / np.maximum(1, d25), 0.0)
        ev50_c = np.where(d50 > 0, 2.0 * self.tp50 / np.maximum(1, d50), 0.0)

        bmae_c = np.full(self.K, np.nan, dtype=np.float64)
        all_errs: List[np.ndarray] = []
        for c in range(self.K):
            if self.b_errs[c]:
                cat = np.concatenate(self.b_errs[c])
                bmae_c[c] = float(cat.mean())
                all_errs.append(cat)
        bmae = float(np.mean(np.concatenate(all_errs))) if all_errs else float("nan")
        grammar = float(self.valid_trans / self.total_trans) if self.total_trans > 0 else 1.0

        out = build_metrics_dict(
            cm_samples=self.cm_samples,
            cm_sec=self.cm_sec,
            gt_counts=self.gt_counts,
            pred_counts=self.pred_counts,
            ev25_c=ev25_c,
            ev25_present=self.present25,
            ev50_c=ev50_c,
            ev50_present=self.present50,
            bmae=bmae,
            bmae_c=bmae_c,
            grammar=grammar,
            K=self.K,
        )
        out["n_recordings"] = int(self.n_recordings)
        out["fs_values"] = sorted({round(f, 6) for f in self.fs_values})
        return out


def aggregate_recording_metrics(
    records: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    K: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Aggregate metrics over ``(preds, targets, fs)`` tuples without cross-recording leaks."""
    acc = RecordingMetricsAccumulator(K=K)
    for preds, targets, fs in records:
        acc.add(preds, targets, fs=fs)
    return acc.finalize()


def evaluate_dataset(
    recordings: Sequence[Recording],
    predictor: Any,
    *,
    fs: Optional[float] = None,
    decoder: Optional[Any] = None,
    progress: Optional[Callable[..., None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Evaluate ``predictor`` across ``recordings`` purely in memory."""
    recs = list(recordings)
    acc = RecordingMetricsAccumulator(K=NUM_CLASSES)
    per_recording: List[Dict[str, Any]] = []
    two_arg = False
    if progress is not None:
        try:
            two_arg = len(inspect.signature(progress).parameters) >= 2
        except (TypeError, ValueError):
            two_arg = False

    def _emit(msg: str, frac: float) -> None:
        if progress is None:
            return
        if two_arg:
            progress(msg, float(frac))
        else:
            progress(float(frac))

    n_total = max(1, len(recs))
    for i, rec in enumerate(recs):
        if should_stop and should_stop():
            raise InterruptedError("Evaluation cancelled")
        _emit(f"{rec.name} ({i + 1}/{len(recs)})", i / n_total)
        ana = rec.load_ana()
        if ana is None:
            continue
        v = rec.load_signal()
        rec_fs = float(fs if fs is not None else (getattr(rec, "fs", 100.0) or 100.0))
        hn = hour_number(rec.signal_paths[0]) if rec.signal_paths else None
        t0 = (hn - 1) * 3600.0 if hn else 0.0

        sub = lambda f, i=i, name=rec.name: _emit(f"{name} ({i + 1}/{len(recs)})", (i + float(f)) / n_total)
        if decoder is not None and getattr(predictor, "kind", "") == "segmenter":
            dense = predictor.predict_dense(v, progress=sub, should_stop=should_stop, decoder=decoder)
        else:
            dense = predictor.predict_dense(v, progress=sub, should_stop=should_stop)

        gt = points_to_dense(ana.points, len(v), fs=rec_fs, t0=t0)
        m = acc.add(dense, gt, fs=rec_fs)
        per_recording.append({
            "name": rec.name,
            "uid": getattr(rec, "uid", ""),
            "fs": rec_fs,
            "overlap_rate": float(m["overlap_rate"]),
            "macro_f1": float(m["macro_f1"]),
            "pd_f1": float(m["pd_f1"]),
            "event_f1_50": float(m["event_f1_50"]),
            "boundary_mae_sec": float(m["boundary_mae_sec"]),
            "grammar_compliance": float(m["grammar_compliance"]),
            "n_samples": int(m["n_samples"]),
        })

    out = acc.finalize()
    out["per_recording"] = per_recording
    _emit("Done", 1.0)
    return out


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
    def __init__(self, main, dataset_filter: Optional[Any] = None):
        super().__init__(main)
        self.main = main
        self.dataset_filter = dataset_filter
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
        self.class_table.setWordWrap(False)
        self.class_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.class_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        ch = self.class_table.horizontalHeader()
        ch.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        ch.setStretchLastSection(False)
        ch.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.class_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._fit_class_table()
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
        for name, col in zip(CLASS_NAMES, get_class_colors()):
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

    def _fit_class_table(self) -> None:
        tbl = self.class_table
        hh = tbl.horizontalHeader()
        hh_fm = hh.fontMetrics()
        cell_fm = tbl.fontMetrics()
        mins: List[int] = []
        for c in range(tbl.columnCount()):
            hdr = tbl.horizontalHeaderItem(c).text() if tbl.horizontalHeaderItem(c) else ""
            w = hh_fm.horizontalAdvance(hdr) + 18
            for r in range(tbl.rowCount()):
                it = tbl.item(r, c)
                if it is not None and it.text():
                    w = max(w, cell_fm.horizontalAdvance(it.text()) + 16)
            mins.append(max(56, w))
        avail = tbl.viewport().width()
        if avail <= 0:
            avail = max(0, self.width() - 48)
        total = sum(mins)
        widths = list(mins)
        if avail > total and total > 0:
            extra = avail - total
            dist = 0
            for c, m_w in enumerate(mins):
                add = int(extra * m_w / total)
                widths[c] += add
                dist += add
            widths[-1] += extra - dist
        for c, w in enumerate(widths):
            tbl.setColumnWidth(c, w)

    def _has_local_val_recordings(self, cfg: dict) -> bool:
        val_ids = set(cfg.get("val_ids", []))
        files = cfg.get("recording_files", [])
        if files and val_ids:
            for d in files:
                if d.get("uid") not in val_ids:
                    continue
                sigs = d.get("signals") or []
                ana = d.get("ana") or ""
                if sigs and all(os.path.isfile(p) for p in sigs) and ana and os.path.isfile(ana):
                    return True
            return False
        data_dir = cfg.get("data_dir", "")
        return bool(data_dir and os.path.isdir(data_dir))

    def _sync_targets(self):
        self.target.clear()
        if self.main.has_signal():
            self.target.addItem("Current recording (manual track)", "current")
        cfg = self._run_config()
        val_names = cfg.get("val_units", [])
        if (
            cfg.get("architecture") == "segmenter"
            and cfg.get("train", {}).get("split_mode") == "recording"
            and val_names
            and self._has_local_val_recordings(cfg)
        ):
            self.target.addItem(f"Held-out validation recordings ({len(val_names)})", "val")
        self.target.addItem("Folder of annotated recordings…", "folder")

    def _recordings_for_target(self, mode: str) -> Optional[List[Recording]]:
        if mode == "folder":
            folders = self.main.train_folders()
            folder = QFileDialog.getExistingDirectory(self, "Folder of annotated recordings (subfolders included)",
                                                      folders[0] if folders else self.main.data_dir)
            if not folder:
                return None
            recs = discover_recordings(folder, recursive=True)
            if self.dataset_filter is not None:
                from .dataset_selection import DatasetFilter, filter_recordings
                flt = self.dataset_filter
                if not isinstance(flt, DatasetFilter):
                    flt = DatasetFilter(
                        include_datasets=getattr(flt, "include_datasets", None),
                        exclude_datasets=getattr(flt, "exclude_datasets", None),
                        include_names=getattr(flt, "include_names", None),
                        exclude_names=getattr(flt, "exclude_names", None),
                        include_uids=getattr(flt, "include_uids", None),
                        exclude_uids=getattr(flt, "exclude_uids", None),
                        root=getattr(flt, "root", None),
                        roots=getattr(flt, "roots", None),
                    )
                recs = filter_recordings(recs, flt)
            return recs
        cfg = self._run_config()
        files = [Recording.from_dict(d) for d in cfg.get("recording_files", [])]
        ids = set(cfg.get("val_ids", []))
        if files and ids:
            return [
                r for r in files
                if r.uid in ids
                and bool(r.signal_paths)
                and all(os.path.isfile(p) for p in r.signal_paths)
                and bool(r.ana_path and os.path.isfile(r.ana_path))
            ]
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
            items = [("Current recording", self.main.v.copy(), list(self.main.manual), self.main.t0, float(self.main.fs))]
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
                    work.append((r.name, r, None, (hn - 1) * 3600.0 if hn else 0.0, float(r.fs)))
            acc = RecordingMetricsAccumulator(K=NUM_CLASSES)
            per = []
            for i, (name, src, pts, t0, fs) in enumerate(work):
                if task.stopped():
                    raise InterruptedError
                task.report(f"{name} ({i + 1}/{len(work)})", i / len(work))
                if isinstance(src, Recording):
                    v = src.load_signal()
                    ana = src.load_ana()
                    if ana is None:
                        raise ValueError(f"Missing or unreadable .ANA file for recording '{name}'")
                    pts = ana.points
                else:
                    v = src
                sub = lambda f, i=i: task.report(f"{name} ({i + 1}/{len(work)})", (i + f) / len(work))
                dense = (pred.predict_dense(v, sub, task.stopped, decoder=decoder) if pred.kind == "segmenter"
                         else pred.predict_dense(v, sub, task.stopped))
                gt = points_to_dense(pts, len(v), fs, t0)
                m = acc.add(dense, gt, fs=fs)
                step = max(1, int(round(fs)))
                per.append({"name": name, "overlap": m["overlap_rate"], "macro_f1": m["macro_f1"],
                            "gt": gt[::step].copy(), "pred": dense[::step].copy(), "t0": t0, "dt": step / fs})
            allm = acc.finalize()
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
        total_h = float(np.sum(m["gt_durations_sec"])) / 3600.0
        self.status.setText(f"{len(per)} recording(s), {total_h:.2f} h of labelled signal. "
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
            name.setBackground(QBrush(QColor(get_class_colors()[c])))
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
        self._fit_class_table()
        self._draw_ethogram()

    def _draw_ethogram(self):
        i = self.rec_combo.currentIndex()
        if not (0 <= i < len(self.per_rec)):
            return
        p = self.per_rec[i]
        dt = float(p.get("dt", 1.0))
        colors = get_class_colors()
        for band, arr in ((self.band_gt, p["gt"]), (self.band_pr, p["pred"])):
            segs = [r for r in runs(arr) if r[0] >= 0]
            band.set_segments(np.array([p["t0"] + s * dt for _, s, _ in segs], float),
                              np.array([p["t0"] + e * dt for _, _, e in segs], float),
                              [QColor(colors[k]) for k, _, _ in segs])
        span = len(p["gt"]) * dt
        self.etho.setXRange(p["t0"], p["t0"] + span, padding=0.01)
        self.etho.setLimits(xMin=p["t0"], xMax=p["t0"] + span)

    def export(self):
        if not self.metrics:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export evaluation", "epg_evaluation.csv", "CSV (*.csv)")
        if not path:
            return
        m = self.metrics
        try:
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
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def reject(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(10000)
        super().reject()
