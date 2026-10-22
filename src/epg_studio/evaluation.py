import os
import json
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, QWidget,
    QFileDialog, QMessageBox, QGroupBox, QCheckBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont
import pyqtgraph as pg

from .epg_io import EPGFileHandler, WAVEFORM_SPECS, IDX_TO_CODE
from .models import load_trained_checkpoint, run_sliding_inference, EPG_CANONICAL_ALLOWED

CLASS_NAMES = [WAVEFORM_SPECS[IDX_TO_CODE[i]]["name"] for i in range(7)]
CLASS_COLORS = [WAVEFORM_SPECS[IDX_TO_CODE[i]]["color"] for i in range(7)]


def _extract_bouts(dense: np.ndarray) -> List[Tuple[int, int, int]]:
    """Extracts contiguous bouts `(cls_idx, start_sample, end_sample)` from a dense array."""
    if len(dense) == 0:
        return []
    changes = np.where(np.diff(dense, prepend=dense[0] - 1) != 0)[0]
    bouts: List[Tuple[int, int, int]] = []
    for i, s_idx in enumerate(changes):
        e_idx = int(changes[i + 1]) if (i + 1) < len(changes) else len(dense)
        bouts.append((int(dense[s_idx]), int(s_idx), e_idx))
    return bouts


def _compute_event_f1_at_iou(
    gt_bouts: List[Tuple[int, int, int]],
    pred_bouts: List[Tuple[int, int, int]],
    iou_thresh: float = 0.50,
    num_classes: int = 7
) -> Tuple[float, np.ndarray]:
    """
    Computes Segmental Event-Based F1@IoU (e.g. IoU >= 0.25 or 0.50) per waveform class.
    Crucial for short biological events like 'pd' and 'E1'.
    """
    f1_per_cls = np.zeros(num_classes, dtype=np.float32)
    present_classes = 0

    for c in range(num_classes):
        gt_c = [(s, e) for cls_i, s, e in gt_bouts if cls_i == c]
        pr_c = [(s, e) for cls_i, s, e in pred_bouts if cls_i == c]
        if not gt_c and not pr_c:
            continue
        if len(gt_c) > 0:
            present_classes += 1
        if not gt_c or not pr_c:
            f1_per_cls[c] = 0.0
            continue

        matched_gt = set()
        tp = 0
        for ps, pe in pr_c:
            best_iou = 0.0
            best_g_idx = -1
            for g_idx, (gs, ge) in enumerate(gt_c):
                if g_idx in matched_gt:
                    continue
                inter = max(0, min(pe, ge) - max(ps, gs))
                if inter > 0:
                    union = max(pe, ge) - min(ps, gs)
                    iou = inter / float(union)
                    if iou > best_iou:
                        best_iou = iou
                        best_g_idx = g_idx
            if best_iou >= iou_thresh and best_g_idx >= 0:
                tp += 1
                matched_gt.add(best_g_idx)

        fp = len(pr_c) - tp
        fn = len(gt_c) - tp
        denom = 2 * tp + fp + fn
        f1_per_cls[c] = (2.0 * tp) / float(denom) if denom > 0 else 0.0

    macro_event_f1 = float(f1_per_cls.sum() / max(1, present_classes))
    return macro_event_f1, f1_per_cls


def _compute_boundary_mae_seconds(
    gt_bouts: List[Tuple[int, int, int]],
    pred_bouts: List[Tuple[int, int, int]],
    fs: int = 100,
    max_search_sec: float = 30.0,
    num_classes: int = 7
) -> Tuple[float, np.ndarray]:
    """
    Measures Mean Absolute Boundary Error (in seconds) between ground-truth .ANA state onsets
    and the closest predicted state onset of the same waveform class.
    """
    mae_per_cls = np.full(num_classes, np.nan, dtype=np.float32)
    all_errors: List[float] = []

    for c in range(num_classes):
        gt_onsets = np.array([s / float(fs) for cls_i, s, _ in gt_bouts if cls_i == c], dtype=np.float32)
        pr_onsets = np.array([s / float(fs) for cls_i, s, _ in pred_bouts if cls_i == c], dtype=np.float32)
        if len(gt_onsets) == 0 or len(pr_onsets) == 0:
            continue
        diffs = np.min(np.abs(gt_onsets[:, None] - pr_onsets[None, :]), axis=1)
        clipped = np.minimum(diffs, max_search_sec)
        mae_per_cls[c] = float(np.mean(clipped))
        all_errors.extend(clipped.tolist())

    overall_mae = float(np.mean(all_errors)) if all_errors else 0.0
    return overall_mae, mae_per_cls


def evaluate_dense_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    fs: int = 100,
    num_classes: int = 7
) -> Dict[str, Any]:
    """
    Computes comprehensive DiscoEPG + temporal segmentation evaluation metrics:
      - DiscoEPG Overlap Rate (OR %)
      - Mean IoU (mIoU %) & Per-Class IoU
      - Cohen's Kappa, Macro F1, Per-Class Precision/Recall/F1
      - Segmental Event F1@25% and Event F1@50%
      - Boundary Timestamp MAE (seconds)
      - Biological Grammar Compliance Rate (%)
      - Ground-Truth vs. Predicted Bout Count & Total Duration (s)
    """
    p_flat = preds.ravel().astype(np.int64)
    t_flat = targets.ravel().astype(np.int64)
    n_total = max(1, len(t_flat))

    # 1. Confusion Matrix & Sample-Level Overlap Rate (OR)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (t_flat, p_flat), 1)

    overlap_rate_or = float(np.trace(cm) / float(n_total))

    # Cohen's Kappa
    pe = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / float(n_total * n_total)
    cohen_kappa = (overlap_rate_or - pe) / (1.0 - pe + 1e-8)

    # 2. Per-Class Precision, Recall, Sample F1, and Jaccard IoU (Class Overlap Rate)
    precision = np.zeros(num_classes, dtype=np.float32)
    recall = np.zeros(num_classes, dtype=np.float32)
    f1_sample = np.zeros(num_classes, dtype=np.float32)
    iou_per_class = np.zeros(num_classes, dtype=np.float32)
    present_mask = np.zeros(num_classes, dtype=bool)

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        if (tp + fn) > 0:
            present_mask[c] = True
        precision[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_sample[c] = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        iou_per_class[c] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    n_present = max(1, int(np.sum(present_mask)))
    macro_f1 = float(np.sum(f1_sample[present_mask]) / n_present)
    mean_iou = float(np.sum(iou_per_class[present_mask]) / n_present)

    # 3. Bout-Level Extraction, Event F1@25/50, Boundary MAE (s), and Grammar Compliance
    gt_bouts = _extract_bouts(t_flat)
    pred_bouts = _extract_bouts(p_flat)

    event_f1_25, ev_f1_25_cls = _compute_event_f1_at_iou(gt_bouts, pred_bouts, iou_thresh=0.25)
    event_f1_50, ev_f1_50_cls = _compute_event_f1_at_iou(gt_bouts, pred_bouts, iou_thresh=0.50)
    boundary_mae_sec, boundary_mae_cls = _compute_boundary_mae_seconds(gt_bouts, pred_bouts, fs=fs)

    # Canonical Biological Grammar Compliance Rate across predicted transitions
    valid_transitions = 0
    total_transitions = max(0, len(pred_bouts) - 1)
    for i in range(total_transitions):
        c_from = pred_bouts[i][0]
        c_to = pred_bouts[i + 1][0]
        if EPG_CANONICAL_ALLOWED[c_from, c_to] > 0.5:
            valid_transitions += 1
    grammar_compliance = (valid_transitions / float(total_transitions)) if total_transitions > 0 else 1.0

    # 4. EPG Behavioral Parameters (GT vs. Pred Bout Counts & Total Durations in seconds)
    gt_bout_counts = np.zeros(num_classes, dtype=np.int64)
    pred_bout_counts = np.zeros(num_classes, dtype=np.int64)
    for cls_i, _, _ in gt_bouts:
        gt_bout_counts[cls_i] += 1
    for cls_i, _, _ in pred_bouts:
        pred_bout_counts[cls_i] += 1

    gt_durations_sec = cm.sum(axis=1).astype(np.float32) / float(fs)
    pred_durations_sec = cm.sum(axis=0).astype(np.float32) / float(fs)

    return {
        "overlap_rate_or": overlap_rate_or,
        "mean_iou": mean_iou,
        "macro_f1": macro_f1,
        "cohen_kappa": cohen_kappa,
        "event_f1_25": event_f1_25,
        "event_f1_50": event_f1_50,
        "boundary_mae_sec": boundary_mae_sec,
        "grammar_compliance": grammar_compliance,
        "confusion_matrix": cm,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1_sample,
        "iou_per_class": iou_per_class,
        "event_f1_25_per_class": ev_f1_25_cls,
        "event_f1_50_per_class": ev_f1_50_cls,
        "boundary_mae_per_class": boundary_mae_cls,
        "gt_bout_counts": gt_bout_counts,
        "pred_bout_counts": pred_bout_counts,
        "gt_durations_sec": gt_durations_sec,
        "pred_durations_sec": pred_durations_sec,
    }


class EvaluationSuiteDialog(QDialog):
    """
    SLEAP / DiscoEPG-Style Model Evaluation Window.
    Allows inspecting validation evaluations saved after training OR running fresh
    evaluations after the fact on validation splits, folders, or the current recording.
    """
    def __init__(self, parent_suite: Any, initial_run_dir: Optional[str] = None):
        super().__init__(parent_suite)
        self.suite = parent_suite
        self.setWindowTitle("EPG-Studio: Model Evaluation & DiscoEPG Overlap Suite")
        self.resize(1180, 780)

        self.current_metrics: Optional[Dict[str, Any]] = None
        # Stores per-recording ethogram traces: list of (rec_name, gt_dense_1hz, pred_dense_1hz, rec_or)
        self.recording_ethograms: List[Tuple[str, np.ndarray, np.ndarray, float]] = []

        self._build_ui()
        self.populate_model_runs(select_dir=initial_run_dir)

    def _build_ui(self):
        main_layout = QVBoxLayout(self)

        # Top Control Bar: Select Model Run + Evaluation Target Dataset + Run On-Demand
        ctrl_group = QGroupBox("Evaluation Configuration (Inspect Saved Validation Metrics or Run Post-Hoc Evaluation)")
        ctrl_layout = QHBoxLayout(ctrl_group)

        ctrl_layout.addWidget(QLabel("Model Run:"))
        self.run_combo = QComboBox()
        self.run_combo.setMinimumWidth(300)
        self.run_combo.currentIndexChanged.connect(self.load_saved_metrics_for_selected_run)
        ctrl_layout.addWidget(self.run_combo)

        ctrl_layout.addWidget(QLabel("Dataset Target:"))
        self.target_combo = QComboBox()
        self.target_combo.addItem("Held-Out Validation Split Recordings (from training_config.json)", "val_split")
        self.target_combo.addItem("Currently Loaded Signal & .ANA in Main Viewer", "current_viewer")
        self.target_combo.addItem("Custom Folder of Paired (.D0x + .ANA) Recordings...", "custom_folder")
        ctrl_layout.addWidget(self.target_combo)

        self.viterbi_eval_chk = QCheckBox("Use Viterbi Grammar")
        self.viterbi_eval_chk.setChecked(True)
        ctrl_layout.addWidget(self.viterbi_eval_chk)

        run_eval_btn = QPushButton("▶ Re-Run Full Evaluation Now")
        run_eval_btn.setStyleSheet("background-color: #29B6F6; color: black; font-weight: bold; padding: 6px 12px;")
        run_eval_btn.clicked.connect(self.run_posthoc_evaluation)
        ctrl_layout.addWidget(run_eval_btn)

        export_btn = QPushButton("Export Report (.CSV / .JSON)")
        export_btn.clicked.connect(self.export_evaluation_report)
        ctrl_layout.addWidget(export_btn)

        main_layout.addWidget(ctrl_group)

        # Headline Summary Banner
        self.summary_banner = QLabel("Select a model run to view validation metrics.")
        self.summary_banner.setStyleSheet(
            "background-color: #1E293B; color: #4FC3F7; font-size: 13px; font-weight: bold; "
            "padding: 10px; border-radius: 5px; border: 1px solid #334155;"
        )
        self.summary_banner.setWordWrap(True)
        main_layout.addWidget(self.summary_banner)

        # 3-Tab Visualization Area
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # Tab 1: Per-Waveform Overlap, Event F1, Boundary MAE & EPG Parameter Concordance
        tab1 = QWidget()
        t1_layout = QVBoxLayout(tab1)
        self.metrics_table = QTableWidget(7, 10)
        self.metrics_table.setHorizontalHeaderLabels([
            "Waveform",
            "Overlap / IoU (%)",
            "Sample F1 (%)",
            "Precision (%)",
            "Recall (%)",
            "Event F1@25 (%)",
            "Event F1@50 (%)",
            "Boundary MAE (s)",
            "GT / Pred Bouts",
            "GT / Pred Total Dur (s)"
        ])
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t1_layout.addWidget(self.metrics_table)
        self.tabs.addTab(tab1, "1. Per-Waveform Overlap & EPG Parameter Concordance")

        # Tab 2: Confusion Matrix Heatmap
        tab2 = QWidget()
        t2_layout = QVBoxLayout(tab2)
        self.cm_table = QTableWidget(7, 7)
        self.cm_table.setHorizontalHeaderLabels([f"Pred {n}" for n in CLASS_NAMES])
        self.cm_table.setVerticalHeaderLabels([f"True {n}" for n in CLASS_NAMES])
        self.cm_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cm_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t2_layout.addWidget(self.cm_table)
        self.tabs.addTab(tab2, "2. Confusion Matrix (Row % & Sample Counts)")

        # Tab 3: DiscoEPG-Style Side-by-Side Ethogram Comparison
        tab3 = QWidget()
        t3_layout = QVBoxLayout(tab3)
        rec_bar = QHBoxLayout()
        rec_bar.addWidget(QLabel("Select Evaluated Recording:"))
        self.ethogram_rec_combo = QComboBox()
        self.ethogram_rec_combo.currentIndexChanged.connect(self._draw_selected_ethogram)
        rec_bar.addWidget(self.ethogram_rec_combo, stretch=1)
        t3_layout.addLayout(rec_bar)

        self.ethogram_plot = pg.PlotWidget(
            title="DiscoEPG-Style Side-by-Side Segmentation Comparison (Top: Ground Truth .ANA | Bottom: Model Prediction)"
        )
        self.ethogram_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.ethogram_plot.setLabel("bottom", "Time (s)")
        self.ethogram_plot.getAxis("left").setTicks([[(0.5, "Predicted"), (1.5, "Ground Truth")]])
        self.ethogram_plot.setYRange(0.0, 2.2)
        self.ethogram_plot.setMouseEnabled(x=True, y=False)
        t3_layout.addWidget(self.ethogram_plot)
        self.tabs.addTab(tab3, "3. Ground-Truth vs. Predicted Ethogram (DiscoEPG View)")

    def populate_model_runs(self, select_dir: Optional[str] = None):
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        models_root = self.suite.models_dir
        if os.path.isdir(models_root):
            subdirs = sorted(
                [os.path.join(models_root, d) for d in os.listdir(models_root) if os.path.isdir(os.path.join(models_root, d))],
                reverse=True
            )
            for d in subdirs:
                if os.path.isfile(os.path.join(d, "best_model.pt")) or os.path.isfile(os.path.join(d, "metrics.val.npz")):
                    self.run_combo.addItem(os.path.basename(d), d)

        if select_dir:
            for i in range(self.run_combo.count()):
                if os.path.normcase(self.run_combo.itemData(i)) == os.path.normcase(select_dir):
                    self.run_combo.setCurrentIndex(i)
                    break
        self.run_combo.blockSignals(False)
        self.load_saved_metrics_for_selected_run()

    def load_saved_metrics_for_selected_run(self):
        run_dir = self.run_combo.currentData()
        if not run_dir or not os.path.isdir(run_dir):
            return
        npz_path = os.path.join(run_dir, "metrics.val.npz")
        if not os.path.isfile(npz_path):
            self.summary_banner.setText(f"No saved metrics.val.npz in {os.path.basename(run_dir)}. Click 'Re-Run Full Evaluation Now'.")
            return

        try:
            data = np.load(npz_path, allow_pickle=True)
            metrics = {k: data[k] for k in data.files}
            # Unpack 0-d scalars
            for scalar_key in [
                "overlap_rate_or", "mean_iou", "macro_f1", "cohen_kappa",
                "event_f1_25", "event_f1_50", "boundary_mae_sec", "grammar_compliance"
            ]:
                if scalar_key in metrics and metrics[scalar_key].ndim == 0:
                    metrics[scalar_key] = float(metrics[scalar_key])
            # Backward compatibility if older metrics.val.npz only had confusion_matrix and f1_per_class
            if "overlap_rate_or" not in metrics and "confusion_matrix" in metrics:
                cm = metrics["confusion_matrix"]
                metrics["overlap_rate_or"] = float(np.trace(cm) / max(1, np.sum(cm)))
                metrics["macro_f1"] = float(metrics.get("val_macro_f1", 0.0))
            self.current_metrics = metrics
            self._populate_tables_from_metrics(metrics, source_label=f"Saved Validation Checkpoint ({os.path.basename(run_dir)})")
        except Exception as exc:
            self.summary_banner.setText(f"Could not read metrics.val.npz: {exc}")

    def run_posthoc_evaluation(self):
        run_dir = self.run_combo.currentData()
        if not run_dir or not os.path.isfile(os.path.join(run_dir, "best_model.pt")):
            QMessageBox.warning(self, "No Model Checkpoint", "Please select a valid trained model run with best_model.pt.")
            return

        ckpt_path = os.path.join(run_dir, "best_model.pt")
        cfg_path = os.path.join(run_dir, "training_config.json")
        cfg = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

        target_mode = self.target_combo.currentData()
        use_viterbi = self.viterbi_eval_chk.isChecked()
        fs = int(cfg.get("sampling_rate_hz", self.suite.fs))
        win_samples = int(cfg.get("window_samples", 4096))

        model, payload = load_trained_checkpoint(ckpt_path)
        arch = payload.get("arch", cfg.get("architecture", "context_unet"))

        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        self.recording_ethograms.clear()

        if target_mode == "current_viewer":
            if len(self.suite.volt_data) == 0 or len(self.suite.annotations) < 2:
                QMessageBox.warning(self, "No Loaded Signal", "Load a recording and ground-truth .ANA file in the main window first.")
                return
            v = self.suite.volt_data
            gt_dense = EPGFileHandler.points_to_dense_labels(self.suite.annotations, len(v), fs=fs)
            pred_dense = run_sliding_inference(
                model, v, arch=arch, fs=fs, window_samples=win_samples, use_viterbi_grammar=use_viterbi
            )
            pred_dense = EPGFileHandler.consolidate_dense_predictions(
                pred_dense, fs=fs, min_duration_sec=2.0
            )
            all_preds.append(pred_dense)
            all_targets.append(gt_dense)
            rec_or = float(np.mean(pred_dense == gt_dense))
            self.recording_ethograms.append(("Current Viewer Recording", gt_dense[::fs], pred_dense[::fs], rec_or))
            source_desc = "Current Viewer Signal"

        else:
            from .trainer import discover_paired_recordings
            if target_mode == "custom_folder":
                folder = QFileDialog.getExistingDirectory(self, "Select Folder of Paired EPG + .ANA Files", self.suite.data_dir)
                if not folder:
                    return
                paired = discover_paired_recordings(folder)
                source_desc = f"Folder: {os.path.basename(folder)} ({len(paired)} recordings)"
            else:
                data_folder = cfg.get("data_dir", self.suite.data_dir)
                all_paired = discover_paired_recordings(data_folder)
                val_names = set(cfg.get("val_recordings", []))
                if val_names:
                    paired = [r for r in all_paired if r.base_name in val_names]
                else:
                    paired = all_paired[-max(1, len(all_paired) // 5):]
                source_desc = f"Held-Out Validation Split ({len(paired)} recordings)"

            if not paired:
                QMessageBox.warning(self, "No Paired Files", "No paired .D0x + .ANA files found for evaluation.")
                return

            for rec in paired:
                pts = EPGFileHandler.load_ana(rec.ana_path)
                if len(rec.signal_paths) > 1 and rec.max_time_sec > 3650.0:
                    _, v = EPGFileHandler.load_stitched_sequence(rec.signal_paths, fs=fs)
                else:
                    _, v = EPGFileHandler.load_signal(rec.signal_paths[0], fs=fs)

                gt_dense = EPGFileHandler.points_to_dense_labels(pts, len(v), fs=fs)
                pred_dense = run_sliding_inference(
                    model, v, arch=arch, fs=fs, window_samples=win_samples, use_viterbi_grammar=use_viterbi
                )
                pred_dense = EPGFileHandler.consolidate_dense_predictions(
                pred_dense, fs=fs, min_duration_sec=2.0
                )
                all_preds.append(pred_dense)
                all_targets.append(gt_dense)
                rec_or = float(np.mean(pred_dense == gt_dense))
                # Downsample to 1 Hz (every `fs` samples) for fast ethogram plotting
                self.recording_ethograms.append((rec.base_name, gt_dense[::fs], pred_dense[::fs], rec_or))

        cat_preds = np.concatenate(all_preds, axis=0)
        cat_targets = np.concatenate(all_targets, axis=0)
        metrics = evaluate_dense_predictions(cat_preds, cat_targets, fs=fs)
        self.current_metrics = metrics

        # Save updated metrics back to run_dir if evaluating validation split
        if target_mode == "val_split":
            np.savez(os.path.join(run_dir, "metrics.val.npz"), **metrics)

        self._populate_tables_from_metrics(metrics, source_label=source_desc)
        self._populate_ethogram_combo()

    def _populate_tables_from_metrics(self, m: Dict[str, Any], source_label: str):
        or_pct = float(m.get("overlap_rate_or", 0.0)) * 100.0
        miou_pct = float(m.get("mean_iou", 0.0)) * 100.0
        mf1_pct = float(m.get("macro_f1", 0.0)) * 100.0
        kappa = float(m.get("cohen_kappa", 0.0))
        ev25_pct = float(m.get("event_f1_25", 0.0)) * 100.0
        ev50_pct = float(m.get("event_f1_50", 0.0)) * 100.0
        b_mae = float(m.get("boundary_mae_sec", 0.0))
        gram_pct = float(m.get("grammar_compliance", 1.0)) * 100.0

        self.summary_banner.setText(
            f"[{source_label}]   "
            f"DiscoEPG Overlap Rate (OR): {or_pct:.2f}%   |   "
            f"Mean IoU: {miou_pct:.2f}%   |   "
            f"Sample Macro F1: {mf1_pct:.2f}%   |   "
            f"Cohen's κ: {kappa:.3f}\n"
            f"Event F1@25%: {ev25_pct:.1f}%   |   "
            f"Event F1@50%: {ev50_pct:.1f}%   |   "
            f"Boundary Offset MAE: {b_mae:.2f} s   |   "
            f"Biological Grammar Compliance: {gram_pct:.1f}%"
        )

        # Populate Tab 1: Per-Class Table
        iou_arr = m.get("iou_per_class", np.zeros(7))
        f1_arr = m.get("f1_per_class", np.zeros(7))
        prec_arr = m.get("precision_per_class", np.zeros(7))
        rec_arr = m.get("recall_per_class", np.zeros(7))
        ev25_arr = m.get("event_f1_25_per_class", np.zeros(7))
        ev50_arr = m.get("event_f1_50_per_class", np.zeros(7))
        bmae_arr = m.get("boundary_mae_per_class", np.full(7, np.nan))
        gt_bouts = m.get("gt_bout_counts", np.zeros(7, dtype=int))
        pr_bouts = m.get("pred_bout_counts", np.zeros(7, dtype=int))
        gt_durs = m.get("gt_durations_sec", np.zeros(7))
        pr_durs = m.get("pred_durations_sec", np.zeros(7))

        for c in range(7):
            w_item = QTableWidgetItem(CLASS_NAMES[c])
            w_item.setBackground(QColor(CLASS_COLORS[c]))
            w_item.setForeground(QColor("#000000"))
            w_item.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            self.metrics_table.setItem(c, 0, w_item)
            self.metrics_table.setItem(c, 1, QTableWidgetItem(f"{iou_arr[c] * 100.0:.1f}%"))
            self.metrics_table.setItem(c, 2, QTableWidgetItem(f"{f1_arr[c] * 100.0:.1f}%"))
            self.metrics_table.setItem(c, 3, QTableWidgetItem(f"{prec_arr[c] * 100.0:.1f}%"))
            self.metrics_table.setItem(c, 4, QTableWidgetItem(f"{rec_arr[c] * 100.0:.1f}%"))
            self.metrics_table.setItem(c, 5, QTableWidgetItem(f"{ev25_arr[c] * 100.0:.1f}%"))
            self.metrics_table.setItem(c, 6, QTableWidgetItem(f"{ev50_arr[c] * 100.0:.1f}%"))
            mae_str = f"{bmae_arr[c]:.2f} s" if np.isfinite(bmae_arr[c]) else "N/A"
            self.metrics_table.setItem(c, 7, QTableWidgetItem(mae_str))
            self.metrics_table.setItem(c, 8, QTableWidgetItem(f"{int(gt_bouts[c])}  /  {int(pr_bouts[c])}"))
            self.metrics_table.setItem(c, 9, QTableWidgetItem(f"{gt_durs[c]:.1f}s  /  {pr_durs[c]:.1f}s"))

        # Populate Tab 2: Confusion Matrix Table
        cm = m.get("confusion_matrix", np.zeros((7, 7), dtype=np.int64))
        row_sums = np.maximum(1, cm.sum(axis=1))
        for r in range(7):
            for c in range(7):
                cnt = int(cm[r, c])
                pct = (cnt / float(row_sums[r])) * 100.0 if cm.sum(axis=1)[r] > 0 else 0.0
                cell = QTableWidgetItem(f"{pct:.1f}%\n({cnt:,})")
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if r == c and pct > 0:
                    alpha = int(np.clip(40 + pct * 1.8, 40, 220))
                    cell.setBackground(QColor(46, 125, 50, alpha))
                elif r != c and pct >= 5.0:
                    alpha = int(np.clip(30 + pct * 2.0, 30, 200))
                    cell.setBackground(QColor(198, 40, 40, alpha))
                self.cm_table.setItem(r, c, cell)

    def _populate_ethogram_combo(self):
        self.ethogram_rec_combo.blockSignals(True)
        self.ethogram_rec_combo.clear()
        for i, (rname, _, _, rec_or) in enumerate(self.recording_ethograms):
            self.ethogram_rec_combo.addItem(f"{rname}  (Overlap Rate OR: {rec_or * 100.0:.2f}%)", i)
        self.ethogram_rec_combo.blockSignals(False)
        if self.recording_ethograms:
            self._draw_selected_ethogram()

    def _draw_selected_ethogram(self):
        self.ethogram_plot.clear()
        idx = self.ethogram_rec_combo.currentIndex()
        if idx < 0 or idx >= len(self.recording_ethograms):
            return
        rname, gt_1hz, pred_1hz, rec_or = self.recording_ethograms[idx]
        self.ethogram_plot.setTitle(
            f"DiscoEPG Segmentation Comparison: {rname} — Overlap Rate (OR): {rec_or * 100.0:.2f}%"
        )

        # Draw Ground Truth (y: 1.15 to 1.85) and Predicted (y: 0.15 to 0.85) ethogram bars
        for row_y, arr in [(1.15, gt_1hz), (0.15, pred_1hz)]:
            bouts = _extract_bouts(arr)
            for cls_i, s_sec, e_sec in bouts:
                if e_sec <= s_sec:
                    continue
                rect_item = pg.QtWidgets.QGraphicsRectItem(float(s_sec), row_y, float(e_sec - s_sec), 0.70)
                c = QColor(CLASS_COLORS[cls_i])
                rect_item.setBrush(pg.mkBrush(c))
                rect_item.setPen(pg.mkPen(None))
                self.ethogram_plot.addItem(rect_item)

        self.ethogram_plot.setXRange(0, len(gt_1hz), padding=0.01)

    def export_evaluation_report(self):
        if not self.current_metrics:
            QMessageBox.warning(self, "No Metrics", "Run or load an evaluation first.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Evaluation Summary CSV", os.path.join(self.suite.models_dir, "epg_eval_report.csv"), "CSV (*.csv)"
        )
        if not path:
            return

        m = self.current_metrics
        rows = []
        for c in range(7):
            rows.append({
                "Waveform": CLASS_NAMES[c],
                "IoU_Overlap_Pct": round(float(m["iou_per_class"][c]) * 100.0, 2),
                "Sample_F1_Pct": round(float(m["f1_per_class"][c]) * 100.0, 2),
                "Precision_Pct": round(float(m["precision_per_class"][c]) * 100.0, 2),
                "Recall_Pct": round(float(m["recall_per_class"][c]) * 100.0, 2),
                "Event_F1_at_25_Pct": round(float(m["event_f1_25_per_class"][c]) * 100.0, 2),
                "Event_F1_at_50_Pct": round(float(m["event_f1_50_per_class"][c]) * 100.0, 2),
                "Boundary_MAE_Sec": round(float(m["boundary_mae_per_class"][c]), 3)
                if np.isfinite(m["boundary_mae_per_class"][c]) else None,
                "GT_Bout_Count": int(m["gt_bout_counts"][c]),
                "Pred_Bout_Count": int(m["pred_bout_counts"][c]),
                "GT_Total_Duration_Sec": round(float(m["gt_durations_sec"][c]), 2),
                "Pred_Total_Duration_Sec": round(float(m["pred_durations_sec"][c]), 2),
            })

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        QMessageBox.information(self, "Export Complete", f"Saved evaluation report to:\n{path}")