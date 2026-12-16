"""Unified loading and prediction for both model families."""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from . import disco
from .decoding import DecoderConfig, frames_to_dense, viterbi
from .epg_io import AnnotationPoint, dense_to_points
from .segmenter import FRAME_HOP, predict_log_posteriors
from .training import load_segmenter_checkpoint

Progress = Optional[Callable[[float], None]]
StopFn = Optional[Callable[[], bool]]


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ModelInfo:
    path: str
    kind: str              # "segmenter" | "disco"
    title: str
    details: str


class Predictor:
    kind = "base"

    def __init__(self, path: str):
        self.path = path

    def predict_dense(self, voltage: np.ndarray, progress: Progress = None, should_stop: StopFn = None) -> np.ndarray:
        raise NotImplementedError

    def predict_points(self, voltage: np.ndarray, t0: float = 0.0, progress: Progress = None,
                       should_stop: StopFn = None, fs: float = 100.0) -> List[AnnotationPoint]:
        dense = self.predict_dense(voltage, progress, should_stop)
        return dense_to_points(dense, voltage, fs=fs, t0=t0)

    def label(self) -> str:
        return os.path.basename(os.path.dirname(self.path)) or os.path.basename(self.path)


class SegmenterPredictor(Predictor):
    kind = "segmenter"

    def __init__(self, path: str, device: Optional[str] = None):
        super().__init__(path)
        self.device = device or default_device()
        self.model, self.stats, self.decoder, self.payload = load_segmenter_checkpoint(path, self.device)

    def decoder_with(self, **overrides) -> DecoderConfig:
        return replace(self.decoder, **{k: v for k, v in overrides.items() if v is not None})

    def predict_dense(self, voltage, progress=None, should_stop=None, decoder: Optional[DecoderConfig] = None):
        n_samples = len(voltage)
        if n_samples == 0:
            if progress:
                progress(1.0)
            return np.zeros(0, dtype=np.int64)
        def p(frac):
            if progress:
                progress(0.85 * frac)
        v_in = np.asarray(voltage, dtype=np.float32)
        if n_samples < FRAME_HOP:
            v_in = np.pad(v_in, (0, FRAME_HOP - n_samples), mode="edge")
        lp = predict_log_posteriors(self.model, v_in, self.device, progress=p, should_stop=should_stop)
        if should_stop and should_stop():
            raise InterruptedError("Inference cancelled")
        path = viterbi(lp, self.stats, decoder or self.decoder)
        if progress:
            progress(1.0)
        return frames_to_dense(path, FRAME_HOP, n_samples)


class DiscoPredictor(Predictor):
    kind = "disco"

    def __init__(self, path: str, device: Optional[str] = None):
        super().__init__(path)
        self.device = device or default_device()
        self.model, self.cfg, self.payload = disco.load_disco_checkpoint(path, self.device)

    def predict_dense(self, voltage, progress=None, should_stop=None):
        pred, _ = disco.segment(self.model, voltage, self.cfg, self.device)
        if progress:
            progress(1.0)
        return pred


def load_predictor(path: str, device: Optional[str] = None) -> Predictor:
    payload_kind = peek_kind(path)
    if payload_kind == "segmenter":
        return SegmenterPredictor(path, device)
    return DiscoPredictor(path, device)


class PredictorCache:
    """Thread-safe LRU cache for loaded ``Predictor`` instances."""

    def __init__(self, max_entries: int = 1):
        self._lock = threading.RLock()
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[Tuple[str, Optional[str]], Predictor] = OrderedDict()

    @staticmethod
    def normalize_key(path: str, device: Optional[str] = None) -> Tuple[str, Optional[str]]:
        return (os.path.normcase(os.path.abspath(path)), device)

    def get(self, path: str, device: Optional[str] = None) -> Predictor:
        key = self.normalize_key(path, device)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
            pred = load_predictor(path) if device is None else load_predictor(path, device)
            self._entries[key] = pred
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            return pred

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def peek_kind(path: str) -> str:
    cfg_path = os.path.join(os.path.dirname(path), "training_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                arch = json.load(f).get("architecture", "")
            if arch == "segmenter":
                return "segmenter"
            if arch.startswith("disco"):
                return "disco"
        except (OSError, ValueError):
            pass
    try:
        with disco._discoepg_aliases():
            obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return "disco"
    if isinstance(obj, dict) and obj.get("kind") == "segmenter":
        return "segmenter"
    return "disco"


def describe_run(run_dir: str) -> ModelInfo:
    """Summary of a model run folder from its training_config.json."""
    path = os.path.join(run_dir, "best_model.pt")
    name = os.path.basename(run_dir)
    cfg = {}
    try:
        with open(os.path.join(run_dir, "training_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        pass
    arch = cfg.get("architecture", "")
    if arch == "segmenter":
        ov, f1 = cfg.get("best_val_overlap"), cfg.get("best_val_macro_f1")
        perf = f"val overlap {ov * 100:.1f}%, macro F1 {f1 * 100:.1f}%" if isinstance(ov, (int, float)) and isinstance(f1, (int, float)) else "not validated"
        dec = cfg.get("decoder_config", {})
        n_recs = cfg.get("n_recordings") if isinstance(cfg.get("n_recordings"), int) else len(cfg.get("recordings", []))
        details = (f"Context segmenter, epoch {cfg.get('best_epoch', '?')} - {perf}\n"
                   f"{n_recs} recordings - decoder min-duration x{dec.get('duration_scale', 1.0)}, "
                   f"prior {dec.get('prior_weight', 0.5)}")
        return ModelInfo(path, "segmenter", name, details)
    if arch.startswith("disco"):
        d = cfg.get("disco", {})
        ts = cfg.get("test_score", {})
        details = (f"DiscoEPG {disco.ARCH_LABELS.get(d.get('arch', ''), d.get('arch', '?'))} ({d.get('method', '?')} features)"
                   f" - window test accuracy {ts.get('accuracy', '?')}%, macro F1 {ts.get('f1', '?')}%")
        return ModelInfo(path, "disco", name, details)
    return ModelInfo(path, "disco", name, "Checkpoint (no training_config.json)")


def list_runs(models_dir: str) -> List[ModelInfo]:
    out = []
    if not os.path.isdir(models_dir):
        return out
    for d in sorted(os.listdir(models_dir), reverse=True):
        full = os.path.join(models_dir, d)
        if os.path.isfile(os.path.join(full, "best_model.pt")):
            out.append(describe_run(full))
    return out
