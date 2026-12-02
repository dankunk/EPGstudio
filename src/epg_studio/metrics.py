"""Segmentation metrics for EPG predictions (no Qt dependencies)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .epg_io import CLASS_NAMES, GRAMMAR, NUM_CLASSES, runs


def _event_f1_counts(
    gt: List[Tuple[int, int, int]],
    pr: List[Tuple[int, int, int]],
    iou: float,
    K: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp_c = np.zeros(K, dtype=np.int64)
    fp_c = np.zeros(K, dtype=np.int64)
    fn_c = np.zeros(K, dtype=np.int64)
    present = np.zeros(K, dtype=bool)
    for c in range(K):
        g = np.array([(s, e) for k, s, e in gt if k == c], dtype=np.int64).reshape(-1, 2)
        p = np.array([(s, e) for k, s, e in pr if k == c], dtype=np.int64).reshape(-1, 2)
        present[c] = len(g) > 0
        if len(g) == 0 or len(p) == 0:
            fp_c[c] = len(p)
            fn_c[c] = len(g)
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
        tp_c[c] = tp
        fp_c[c] = len(p) - tp
        fn_c[c] = len(g) - tp
    return tp_c, fp_c, fn_c, present


def _event_f1(gt: List[Tuple[int, int, int]], pr: List[Tuple[int, int, int]], iou: float, K: int):
    tp_c, fp_c, fn_c, present = _event_f1_counts(gt, pr, iou, K)
    denom = 2 * tp_c + fp_c + fn_c
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(denom > 0, 2.0 * tp_c / denom, 0.0)
    macro = float(f1[present].mean()) if present.any() else 0.0
    return macro, f1


def _boundary_errors(gt, pr, fs: float, K: int, max_sec: float = 30.0) -> List[np.ndarray]:
    per_errs: List[np.ndarray] = []
    for c in range(K):
        g = np.array([s for k, s, _ in gt if k == c], dtype=np.float64) / fs
        p = np.array([s for k, s, _ in pr if k == c], dtype=np.float64) / fs
        if len(g) == 0 or len(p) == 0:
            per_errs.append(np.zeros(0, dtype=np.float64))
            continue
        idx = np.clip(np.searchsorted(p, g), 1, len(p)) if len(p) > 1 else np.zeros(len(g), dtype=int)
        if len(p) > 1:
            d = np.minimum(np.abs(g - p[idx - 1]), np.abs(g - p[np.minimum(idx, len(p) - 1)]))
        else:
            d = np.abs(g - p[0])
        per_errs.append(np.minimum(d, max_sec))
    return per_errs


def _boundary_mae(gt, pr, fs: float, K: int, max_sec: float = 30.0):
    errs = _boundary_errors(gt, pr, fs, K, max_sec=max_sec)
    per = np.array([float(e.mean()) if len(e) else np.nan for e in errs], dtype=np.float64)
    non_empty = [e for e in errs if len(e)]
    all_mean = float(np.mean(np.concatenate(non_empty))) if non_empty else float("nan")
    return all_mean, per


def build_metrics_dict(
    cm_samples: np.ndarray,
    cm_sec: np.ndarray,
    gt_counts: np.ndarray,
    pred_counts: np.ndarray,
    ev25_c: np.ndarray,
    ev25_present: np.ndarray,
    ev50_c: np.ndarray,
    ev50_present: np.ndarray,
    bmae: float,
    bmae_c: np.ndarray,
    grammar: float,
    K: int = NUM_CLASSES,
) -> Dict[str, Any]:
    total_sec = float(cm_sec.sum())
    nv_sec = total_sec if total_sec > 0.0 else 1.0
    overlap = float(np.trace(cm_sec) / nv_sec) if total_sec > 0.0 else 0.0
    pe = float(np.sum(cm_sec.sum(1) * cm_sec.sum(0))) / float(nv_sec * nv_sec) if total_sec > 0.0 else 0.0
    kappa = (overlap - pe) / (1.0 - pe + 1e-12) if total_sec > 0.0 else 0.0

    tp = np.diag(cm_sec).astype(np.float64)
    fp = cm_sec.sum(0) - tp
    fn = cm_sec.sum(1) - tp
    present = (tp + fn) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    miou = float(iou[present].mean()) if present.any() else 0.0
    ev25 = float(ev25_c[ev25_present].mean()) if ev25_present.any() else 0.0
    ev50 = float(ev50_c[ev50_present].mean()) if ev50_present.any() else 0.0

    gt_dur = cm_sec.sum(1).astype(np.float64)
    pred_dur = cm_sec.sum(0).astype(np.float64)
    pd_idx = CLASS_NAMES.index("pd") if K > CLASS_NAMES.index("pd") else K - 1
    names = list(CLASS_NAMES[:K]) if K <= len(CLASS_NAMES) else [f"class_{c}" for c in range(K)]
    per_class = {
        names[c]: {
            "f1": float(f1[c]),
            "precision": float(precision[c]),
            "recall": float(recall[c]),
            "iou": float(iou[c]),
            "event_f1_25": float(ev25_c[c]),
            "event_f1_50": float(ev50_c[c]),
            "boundary_mae_sec": float(bmae_c[c]),
            "gt_bout_counts": int(gt_counts[c]),
            "pred_bout_counts": int(pred_counts[c]),
            "gt_durations_sec": float(gt_dur[c]),
            "pred_durations_sec": float(pred_dur[c]),
        }
        for c in range(K)
    }

    return {
        "overlap_rate": overlap,
        "mean_iou": miou,
        "macro_f1": macro_f1,
        "pd_f1": float(f1[pd_idx]) if K > 0 else 0.0,
        "pd_event_f1_50": float(ev50_c[pd_idx]) if K > 0 else 0.0,
        "cohen_kappa": kappa,
        "event_f1_25": ev25,
        "event_f1_50": ev50,
        "boundary_mae_sec": bmae,
        "grammar_compliance": grammar,
        "confusion_matrix": cm_samples,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1,
        "iou_per_class": iou,
        "event_f1_25_per_class": ev25_c,
        "event_f1_50_per_class": ev50_c,
        "boundary_mae_per_class": bmae_c,
        "gt_bout_counts": gt_counts,
        "pred_bout_counts": pred_counts,
        "gt_durations_sec": gt_dur,
        "pred_durations_sec": pred_dur,
        "per_class": per_class,
        "n_samples": int(cm_samples.sum()),
    }


def evaluate(preds: np.ndarray, targets: np.ndarray, fs: float = 100.0, K: int = NUM_CLASSES) -> Dict[str, Any]:
    """Compare per-sample (or per-frame) label arrays. Target samples < 0
    (unlabelled or classes without a model label) are excluded from sample-level
    and bout-level scores. ``fs`` is the rate of the arrays (100 for samples, 4 for frames)."""
    p = np.asarray(preds, dtype=np.int64).ravel()
    t = np.asarray(targets, dtype=np.int64).ravel()
    n = min(len(p), len(t))
    p, t = p[:n], t[:n]
    valid = (t >= 0) & (p >= 0)
    pv, tv = p[valid], t[valid]

    cm = np.bincount(tv * K + pv, minlength=K * K).reshape(K, K).astype(np.int64)
    cm_sec = cm.astype(np.float64) / float(fs)

    gt_b = [r for r in runs(t) if r[0] >= 0]
    p_masked = np.where(t >= 0, p, -1)
    pr_b = [r for r in runs(p_masked) if r[0] >= 0]

    ev25, ev25_c = _event_f1(gt_b, pr_b, 0.25, K)
    ev50, ev50_c = _event_f1(gt_b, pr_b, 0.50, K)
    ev25_present = np.array([any(k == c for k, _, _ in gt_b) for c in range(K)], dtype=bool)
    ev50_present = ev25_present.copy()
    bmae, bmae_c = _boundary_mae(gt_b, pr_b, fs, K)

    trans = [(a[0], b[0]) for a, b in zip(pr_b[:-1], pr_b[1:]) if a[2] == b[1]]
    grammar = float(np.mean([GRAMMAR[a, b] for a, b in trans])) if trans else 1.0

    gt_counts = np.bincount([b[0] for b in gt_b], minlength=K)[:K]
    pred_counts = np.bincount([b[0] for b in pr_b], minlength=K)[:K]

    return build_metrics_dict(
        cm_samples=cm,
        cm_sec=cm_sec,
        gt_counts=gt_counts,
        pred_counts=pred_counts,
        ev25_c=ev25_c,
        ev25_present=ev25_present,
        ev50_c=ev50_c,
        ev50_present=ev50_present,
        bmae=bmae,
        bmae_c=bmae_c,
        grammar=grammar,
        K=K,
    )
