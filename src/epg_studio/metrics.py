"""Segmentation metrics for EPG predictions (no Qt dependencies)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .epg_io import GRAMMAR, NUM_CLASSES, runs


def _event_f1(gt: List[Tuple[int, int, int]], pr: List[Tuple[int, int, int]], iou: float, K: int):
    f1 = np.zeros(K, dtype=np.float64)
    present = np.zeros(K, dtype=bool)
    for c in range(K):
        g = np.array([(s, e) for k, s, e in gt if k == c], dtype=np.int64).reshape(-1, 2)
        p = np.array([(s, e) for k, s, e in pr if k == c], dtype=np.int64).reshape(-1, 2)
        present[c] = len(g) > 0
        if len(g) == 0 or len(p) == 0:
            continue
        matched = np.zeros(len(g), dtype=bool)
        tp = 0
        gi = 0
        for ps, pe in p:   # both lists are time ordered: sweep candidate gt bouts
            while gi < len(g) and g[gi, 1] <= ps:
                gi += 1
            best, best_j = 0.0, -1
            j = gi
            while j < len(g) and g[j, 0] < pe:
                if not matched[j]:
                    inter = min(pe, g[j, 1]) - max(ps, g[j, 0])
                    union = max(pe, g[j, 1]) - min(ps, g[j, 0])
                    val = inter / union if union > 0 else 0.0
                    if val > best:
                        best, best_j = val, j
                j += 1
            if best_j >= 0 and best >= iou:
                matched[best_j] = True
                tp += 1
        fp, fn = len(p) - tp, len(g) - tp
        f1[c] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    macro = float(f1[present].mean()) if present.any() else 0.0
    return macro, f1


def _boundary_mae(gt, pr, fs: float, K: int, max_sec: float = 30.0):
    per = np.full(K, np.nan)
    allerr: List[float] = []
    for c in range(K):
        g = np.array([s for k, s, _ in gt if k == c], dtype=np.float64) / fs
        p = np.array([s for k, s, _ in pr if k == c], dtype=np.float64) / fs
        if len(g) == 0 or len(p) == 0:
            continue
        idx = np.clip(np.searchsorted(p, g), 1, len(p)) if len(p) > 1 else np.zeros(len(g), dtype=int)
        if len(p) > 1:
            d = np.minimum(np.abs(g - p[idx - 1]), np.abs(g - p[np.minimum(idx, len(p) - 1)]))
        else:
            d = np.abs(g - p[0])
        d = np.minimum(d, max_sec)
        per[c] = d.mean()
        allerr.extend(d.tolist())
    return (float(np.mean(allerr)) if allerr else float("nan")), per


def evaluate(preds: np.ndarray, targets: np.ndarray, fs: float = 100.0, K: int = NUM_CLASSES) -> Dict[str, Any]:
    """Compare per-sample (or per-frame) label arrays. Target samples < 0
    (unlabelled or classes without a model label) are excluded from sample-level
    scores. ``fs`` is the rate of the arrays (100 for samples, 4 for frames)."""
    p = np.asarray(preds, dtype=np.int64).ravel()
    t = np.asarray(targets, dtype=np.int64).ravel()
    n = min(len(p), len(t))
    p, t = p[:n], t[:n]
    valid = (t >= 0) & (p >= 0)
    pv, tv = p[valid], t[valid]
    nv = max(1, len(tv))

    cm = np.bincount(tv * K + pv, minlength=K * K).reshape(K, K).astype(np.int64)
    overlap = float(np.trace(cm) / nv)
    pe = float(np.sum(cm.sum(1) * cm.sum(0))) / float(nv * nv)
    kappa = (overlap - pe) / (1.0 - pe + 1e-12)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = (tp + fn) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    miou = float(iou[present].mean()) if present.any() else 0.0

    gt_b = [r for r in runs(t) if r[0] >= 0]
    pr_b = [r for r in runs(p) if r[0] >= 0]
    ev25, ev25_c = _event_f1(gt_b, pr_b, 0.25, K)
    ev50, ev50_c = _event_f1(gt_b, pr_b, 0.50, K)
    bmae, bmae_c = _boundary_mae(gt_b, pr_b, fs, K)

    trans = [(a[0], b[0]) for a, b in zip(pr_b[:-1], pr_b[1:]) if a[2] == b[1]]
    grammar = float(np.mean([GRAMMAR[a, b] for a, b in trans])) if trans else 1.0

    return {
        "overlap_rate": overlap, "mean_iou": miou, "macro_f1": macro_f1, "cohen_kappa": kappa,
        "event_f1_25": ev25, "event_f1_50": ev50, "boundary_mae_sec": bmae, "grammar_compliance": grammar,
        "confusion_matrix": cm, "precision_per_class": precision, "recall_per_class": recall,
        "f1_per_class": f1, "iou_per_class": iou, "event_f1_25_per_class": ev25_c,
        "event_f1_50_per_class": ev50_c, "boundary_mae_per_class": bmae_c,
        "gt_bout_counts": np.bincount([b[0] for b in gt_b], minlength=K)[:K],
        "pred_bout_counts": np.bincount([b[0] for b in pr_b], minlength=K)[:K],
        "gt_durations_sec": cm.sum(1) / fs, "pred_durations_sec": cm.sum(0) / fs,
        "n_samples": int(len(tv)),
    }
