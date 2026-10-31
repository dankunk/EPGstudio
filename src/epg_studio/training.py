"""Training loop for the EPG context segmenter (no Qt dependencies)."""
from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoding import DecoderConfig, DecoderStats, estimate_stats, frame_labels_from_dense, viterbi
from .epg_io import CLASS_NAMES, NUM_CLASSES, Recording, label_map, points_to_dense, runs
from .metrics import evaluate
from .segmenter import (FRAME_HOP, FRAME_SEC, SegmenterConfig, build_segmenter, normalize_recording,
                        predict_log_posteriors)

ProgressFn = Callable[[str, float], None]


@dataclass
class SegTrainConfig:
    epochs: int = 40
    batch_size: int = 8
    crop_sec: float = 900.0
    steps_per_epoch: int = 0           # 0 = about one pass over the training hours
    lr: float = 2e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    rare_sampling: float = 0.5         # fraction of crops centred on a randomly chosen class
    val_fraction: float = 0.2
    split_mode: str = "recording"      # "recording" or "block"
    val_hours_per_epoch: float = 12.0  # sampled evenly across all validation recordings
    calibrate_full: bool = False       # calibrate on all validation data (slower) instead of the per-epoch sample
    patience: int = 10
    seed: int = 42
    augment: bool = True
    calibrate_decoder: bool = True
    model: Dict = field(default_factory=lambda: asdict(SegmenterConfig()))


@dataclass
class _Unit:
    name: str
    signal: np.ndarray        # normalised, 100 Hz
    frames: np.ndarray        # frame labels (4 Hz)
    uid: str = ""


def _load_units(recordings: Sequence[Recording], progress: Optional[ProgressFn]) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for i, rec in enumerate(recordings):
        ana = rec.load_ana()
        if ana is None:
            continue
        v = rec.load_signal()
        dense = points_to_dense(ana.points, len(v))
        if not np.any(dense >= 0):
            continue
        vn, _, _ = normalize_recording(v)
        n = (len(vn) // FRAME_HOP) * FRAME_HOP
        out.append((rec.name, vn[:n], frame_labels_from_dense(dense[:n], FRAME_HOP), rec.uid))
        if progress:
            progress(f"Loading {rec.name}", (i + 1) / max(1, len(recordings)))
    return out


def split_units(data, cfg: SegTrainConfig) -> Tuple[List[_Unit], List[_Unit]]:
    rng = np.random.default_rng(cfg.seed)
    train, val = [], []
    if cfg.split_mode == "recording" and len(data) >= 4:
        n_val = max(1, int(round(len(data) * cfg.val_fraction)))
        val_idx = set(rng.permutation(len(data))[:n_val].tolist())
        for i, (name, v, f, uid) in enumerate(data):
            (val if i in val_idx else train).append(_Unit(name, v, f, uid))
        return train, val
    guard = int(60 / FRAME_SEC)
    for i, (name, v, f, uid) in enumerate(data):
        T = len(f)
        vlen = int(T * cfg.val_fraction)
        pos = (i % 4) / 4.0
        v0 = int((T - vlen) * pos)
        v1 = v0 + vlen
        val.append(_Unit(f"{name} [val]", v[v0 * FRAME_HOP: v1 * FRAME_HOP], f[v0:v1], uid))
        if v0 - guard > 0:
            train.append(_Unit(f"{name} [a]", v[: (v0 - guard) * FRAME_HOP], f[: v0 - guard], uid))
        if T - (v1 + guard) > 0:
            train.append(_Unit(f"{name} [b]", v[(v1 + guard) * FRAME_HOP:], f[v1 + guard:], uid))
    return train, val


class CropSampler:
    def __init__(self, units: List[_Unit], crop_frames: int, rare_sampling: float, seed: int):
        self.units = units
        self.crop = crop_frames
        self.rare = rare_sampling
        self.rng = np.random.default_rng(seed)
        lengths = np.array([len(u.frames) for u in units], dtype=np.float64)
        self.p_unit = lengths / lengths.sum()
        self.bouts: Dict[int, List[Tuple[int, int, int]]] = {k: [] for k in range(NUM_CLASSES)}
        for ui, u in enumerate(units):
            for k, s, e in runs(u.frames):
                if k >= 0:
                    self.bouts[k].append((ui, s, e))
        self.classes = [k for k, b in self.bouts.items() if b]

    def sample(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.classes and self.rng.random() < self.rare:
            k = self.classes[self.rng.integers(len(self.classes))]
            ui, s, e = self.bouts[k][self.rng.integers(len(self.bouts[k]))]
            centre = self.rng.integers(s, max(s + 1, e))
            start = centre - self.rng.integers(self.crop // 8, max(self.crop // 8 + 1, 7 * self.crop // 8))
        else:
            ui = self.rng.choice(len(self.units), p=self.p_unit)
            start = self.rng.integers(-self.crop // 4, max(1, len(self.units[ui].frames) - 3 * self.crop // 4))
        u = self.units[ui]
        T = len(u.frames)
        start = int(np.clip(start, 0, max(0, T - self.crop)))
        end = min(T, start + self.crop)
        x = u.signal[start * FRAME_HOP: end * FRAME_HOP]
        y = u.frames[start:end]
        if end - start < self.crop:
            pad = self.crop - (end - start)
            x = np.pad(x, (0, pad * FRAME_HOP), mode="edge")
            y = np.pad(y, (0, pad), constant_values=-1)
        return x, y


def _augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.8:
        x = x * rng.uniform(0.85, 1.18) + rng.uniform(-0.15, 0.15)
    if rng.random() < 0.5:
        x = x + rng.normal(0.0, rng.uniform(0.0, 0.03), size=x.shape).astype(np.float32)
    return x.astype(np.float32)


def save_segmenter_checkpoint(path: str, model: nn.Module, stats: DecoderStats, decoder: DecoderConfig,
                              config: dict, extra: Optional[dict] = None) -> None:
    payload = {
        "kind": "segmenter", "version": 1, "classes": list(CLASS_NAMES), "fs": 100, "frame_hop": FRAME_HOP,
        "model_hparams": asdict(model.cfg), "model_state_dict": model.state_dict(),
        "decoder_stats": stats.to_dict(), "decoder_config": asdict(decoder), "config": config,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_segmenter_checkpoint(path: str, device: str = "cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_segmenter(payload.get("model_hparams"))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    stats = DecoderStats.from_dict(payload["decoder_stats"])
    dec = DecoderConfig(**{k: v for k, v in payload.get("decoder_config", {}).items()
                           if k in DecoderConfig.__dataclass_fields__})
    return model, stats, dec, payload


def validation_view(units: List[_Unit], max_hours: Optional[float], min_block_sec: float = 1800.0,
                    max_blocks: int = 4) -> List[_Unit]:
    """A representative subset of the validation data, at most ``max_hours`` long.

    Each recording contributes an equal share, taken as up to ``max_blocks``
    evenly spaced blocks (each at least ``min_block_sec`` long) so the sample
    covers whole recordings rather than only their starts. ``None``/0 = all."""
    total = sum(len(u.frames) for u in units)
    if not max_hours or total * FRAME_SEC <= max_hours * 3600:
        return list(units)
    share = int(max_hours * 3600 / FRAME_SEC / max(1, len(units)))
    min_block = int(min_block_sec / FRAME_SEC)
    out: List[_Unit] = []
    for u in units:
        T = len(u.frames)
        if T <= share:
            out.append(u)
            continue
        n_blocks = int(np.clip(share // max(1, min_block), 1, max_blocks))
        blen = share // n_blocks
        starts = np.linspace(0, T - blen, n_blocks).astype(int)
        for b, s0 in enumerate(starts):
            out.append(_Unit(f"{u.name} #{b + 1}", u.signal[s0 * FRAME_HOP:(s0 + blen) * FRAME_HOP],
                             u.frames[s0:s0 + blen], u.uid))
    return out


def _posteriors(model, units: List[_Unit], device, should_stop=None,
                report: Optional[Callable[[str, float], None]] = None):
    """Network log posteriors per unit, the matching frame targets, and the mean
    frame-level validation loss (NLL of the annotated class, before decoding)."""
    lps, tgts = [], []
    nll_sum, nll_n = 0.0, 0
    for ui, u in enumerate(units):
        if should_stop and should_stop():
            raise InterruptedError("Validation cancelled")
        if report:
            report(f"{ui + 1}/{len(units)}", ui / max(1, len(units)))
        lp = (predict_log_posteriors(model, u.signal, device=device, should_stop=should_stop, normalize=False)
              if len(u.frames) else np.zeros((0, NUM_CLASSES), dtype=np.float32))
        tgt = u.frames[: len(lp)]
        ok = tgt >= 0
        if ok.any():
            nll_sum += float(-lp[np.flatnonzero(ok), tgt[ok]].sum())
            nll_n += int(ok.sum())
        lps.append(lp)
        tgts.append(tgt)
    return lps, tgts, nll_sum / max(1, nll_n)


def _decode_and_score(lps, tgts, stats: DecoderStats, decoders: Sequence[DecoderConfig], should_stop=None,
                      report: Optional[Callable[[str, float], None]] = None) -> List[dict]:
    t = np.concatenate(tgts) if tgts else np.zeros(0, dtype=np.int64)
    out = []
    for j, d in enumerate(decoders):
        if should_stop and should_stop():
            raise InterruptedError("Validation cancelled")
        if report and len(decoders) > 1:
            report(f"setting {j + 1}/{len(decoders)}", j / len(decoders))
        p = [viterbi(lp, stats, d) for lp in lps]
        out.append(evaluate(np.concatenate(p) if p else np.zeros(0, dtype=np.int64), t, fs=1.0 / FRAME_SEC))
    return out


def _validate(model, units: List[_Unit], stats: DecoderStats, decoders: Sequence[DecoderConfig], device,
              max_frames: Optional[int] = None, should_stop=None,
              report: Optional[Callable[[str, float], None]] = None) -> Tuple[List[dict], float]:
    """Network + decoding on ``units`` with each decoder config; returns one
    metric dict per decoder and the mean frame-level validation loss."""
    if max_frames is not None:
        units = [_Unit(u.name, u.signal[: max_frames * FRAME_HOP], u.frames[:max_frames], u.uid) for u in units]
    rp = (lambda m, f: report(f"recording {m}", f)) if report else None
    lps, tgts, nll = _posteriors(model, units, device, should_stop, rp)
    return _decode_and_score(lps, tgts, stats, decoders, should_stop, report), nll


def score_of(m: dict) -> float:
    return 0.5 * m["overlap_rate"] + 0.5 * m["macro_f1"]


def lr_factor(step: int, total: int, warmup_frac: float = 0.1) -> float:
    """Linear warm-up then cosine decay (similar to one-cycle, but defined per
    step so a resumed run can be given more epochs)."""
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return 0.04 + 0.96 * step / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog))


def read_run_config(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "training_config.json"), encoding="utf-8") as f:
        return json.load(f)


def train_segmenter(recordings: Sequence[Recording], cfg: SegTrainConfig, out_dir: str, run_name: str = "segmenter",
                    progress: Optional[ProgressFn] = None, should_stop: Optional[Callable[[], bool]] = None,
                    on_epoch: Optional[Callable[[dict], None]] = None, log: Optional[Callable[[str], None]] = None,
                    device: Optional[str] = None,
                    on_batch: Optional[Callable[[float, float], None]] = None,
                    init_from: Optional[str] = None, resume_from: Optional[str] = None,
                    meta: Optional[dict] = None) -> Tuple[str, dict]:
    """Train the context segmenter.

    * ``init_from``: start a new run from the weights of an existing checkpoint
      (fine-tuning; architecture comes from that checkpoint).
    * ``resume_from``: a run folder (or its ``last_model.pt``) to continue in place,
      with its optimiser state, epoch count and data split. Only ``cfg.epochs`` is
      taken from ``cfg``; everything else comes from the original run.
    ``on_batch(epoch_fraction, loss)`` is called about 25 times per epoch for live loss plots."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    say = log or (lambda s: None)

    resume = None
    if resume_from:
        ckpt = resume_from if resume_from.endswith(".pt") else os.path.join(resume_from, "last_model.pt")
        resume = torch.load(ckpt, map_location=device, weights_only=False)
        if "optimizer_state_dict" not in resume:
            raise ValueError("This run was saved before resuming was supported. Use 'Fine-tune from a checkpoint' instead.")
        prev = resume["config"]
        new_epochs = max(cfg.epochs, int(resume.get("epoch", 0)) + 1)
        cfg = SegTrainConfig(**{k: v for k, v in prev["train"].items() if k in SegTrainConfig.__dataclass_fields__})
        cfg.epochs = new_epochs
    torch.manual_seed(cfg.seed + (int(resume["epoch"]) if resume else 0))
    np.random.seed(cfg.seed)

    data = _load_units(recordings, progress)
    if not data:
        raise ValueError("No recordings with usable annotations were found.")
    train_units, val_units = split_units(data, cfg)
    if not train_units or not val_units:
        raise ValueError("Not enough data to form training and validation sets.")
    if resume:
        prev = resume["config"]
        if [u.name for u in val_units] != prev.get("val_units") or [u.name for u in train_units] != prev.get("train_units"):
            say("Warning: the recordings differ from the original run, so the train/validation split changed.")

    if resume:
        stats = DecoderStats.from_dict(resume["decoder_stats"])
    else:
        stats = estimate_stats([u.frames for u in train_units], FRAME_SEC)
    crop_frames = int(cfg.crop_sec / FRAME_SEC)
    crop_frames -= crop_frames % 8
    sampler = CropSampler(train_units, crop_frames, cfg.rare_sampling,
                          cfg.seed + (int(resume["epoch"]) * 7919 if resume else 0))
    train_hours = sum(len(u.frames) for u in train_units) * FRAME_SEC / 3600
    steps = cfg.steps_per_epoch or int(np.clip(train_hours * 3600 / cfg.crop_sec / cfg.batch_size, 20, 300))

    init_payload = None
    if resume:
        model = build_segmenter(resume.get("model_hparams")).to(device)
        model.load_state_dict(resume["model_state_dict"])
    elif init_from:
        init_payload = torch.load(init_from, map_location=device, weights_only=False)
        if not isinstance(init_payload, dict) or init_payload.get("kind") != "segmenter":
            raise ValueError("Fine-tuning needs a context-segmenter checkpoint.")
        model = build_segmenter(init_payload.get("model_hparams")).to(device)
        model.load_state_dict(init_payload["model_state_dict"])
        cfg.model = dict(init_payload.get("model_hparams", cfg.model))
    else:
        model = build_segmenter(cfg.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if resume:
        opt.load_state_dict(resume["optimizer_state_dict"])
    total_steps = steps * cfg.epochs
    global_step = int(resume.get("global_step", 0)) if resume else 0
    rng = np.random.default_rng(cfg.seed + 1 + global_step)

    if resume:
        run_dir = os.path.dirname(ckpt)
        config = dict(resume["config"])
        config["train"] = asdict(cfg)
        config.setdefault("resumed", []).append({"at_epoch": int(resume["epoch"]),
                                                 "time": datetime.now().strftime("%y%m%d_%H%M%S"),
                                                 "epochs": cfg.epochs})
        say(f"Resuming {os.path.basename(run_dir)} at epoch {int(resume['epoch']) + 1} of {cfg.epochs}")
    else:
        stamp = datetime.now().strftime("%y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_name) or "segmenter"
        run_dir = os.path.join(out_dir, f"{stamp}.segmenter.{safe}.n={len(data)}")
        os.makedirs(run_dir, exist_ok=True)
        config = {"run_name": run_name, "created": stamp, "architecture": "segmenter", "train": asdict(cfg),
                  "train_units": [u.name for u in train_units], "val_units": [u.name for u in val_units],
                  "val_ids": sorted({u.uid for u in val_units}),
                  "recordings": [r.name for r in recordings],
                  "recording_files": [r.to_dict() for r in recordings],
                  "label_map": {str(k): v for k, v in label_map().items()},
                  "initialized_from": init_from, "n_params": n_params, "device": device,
                  "data_dir": os.path.dirname(recordings[0].signal_paths[0]) if recordings else ""}
        config.update(meta or {})
        if init_from:
            say(f"Fine-tuning from {os.path.basename(os.path.dirname(init_from))}")
    with open(os.path.join(run_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    say(f"{len(train_units)} training / {len(val_units)} validation units, {train_hours:.1f} h of training data, "
        f"{steps} steps/epoch, {n_params / 1e3:.0f}k parameters, device={device}")
    _vv = validation_view(val_units, cfg.val_hours_per_epoch)
    say(f"Validation each epoch on {sum(len(u.frames) for u in _vv) * FRAME_SEC / 3600:.1f} h sampled from "
        f"{len(val_units)} validation unit(s)")

    log_path = os.path.join(run_dir, "training_log.csv")
    if not (resume and os.path.isfile(log_path)):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_overlap", "val_macro_f1", "val_event_f1_50",
                                    "score", "best"])

    ts = resume.get("train_state", {}) if resume else {}
    counts = np.asarray(ts.get("counts", np.zeros(NUM_CLASSES)), dtype=np.float64)
    best_score, best_epoch, stale = ts.get("best_score", -1.0), ts.get("best_epoch", 0), ts.get("stale", 0)
    history = list(ts.get("history", []))
    start_epoch = int(resume["epoch"]) + 1 if resume else 1
    best_path = os.path.join(run_dir, "best_model.pt")
    val_view = validation_view(val_units, cfg.val_hours_per_epoch)
    val_view_h = sum(len(u.frames) for u in val_view) * FRAME_SEC / 3600
    best_post = None            # network output of the best epoch on val_view, reused for calibration
    decoder = DecoderConfig(prior_weight=0.5)
    t_start = time.perf_counter()
    batch_every = max(1, steps // 25)
    ema = None
    for row in history:                      # replay earlier epochs into the live plot
        if on_epoch:
            on_epoch(dict(row, replay=True))

    for epoch in range(start_epoch, cfg.epochs + 1):
        if should_stop and should_stop():
            break
        model.train()
        loss_sum = 0.0
        for step in range(steps):
            if should_stop and should_stop():
                break
            xs, ys = zip(*(sampler.sample() for _ in range(cfg.batch_size)))
            if cfg.augment:
                xs = [_augment(x, rng) for x in xs]
            x = torch.from_numpy(np.stack(xs)).to(device)
            y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
            yv = y[y >= 0].cpu().numpy()
            counts += np.bincount(yv, minlength=NUM_CLASSES)[:NUM_CLASSES]
            logits = model(x)
            loss = F.cross_entropy(logits, y, ignore_index=-1, label_smoothing=cfg.label_smoothing)
            for g in opt.param_groups:
                g["lr"] = cfg.lr * lr_factor(global_step, total_steps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            global_step += 1
            loss_sum += float(loss.item())
            ema = float(loss.item()) if ema is None else 0.9 * ema + 0.1 * float(loss.item())
            if on_batch and (step % batch_every == 0 or step == steps - 1):
                on_batch((epoch - 1) + (step + 1) / steps, ema)
            if progress and (step % 5 == 0 or step == steps - 1):
                progress(f"Epoch {epoch}/{cfg.epochs}  step {step + 1}/{steps}  loss {loss_sum / (step + 1):.3f}",
                         ((epoch - 1) + (step + 1) / steps) / cfg.epochs)
        train_loss = loss_sum / max(1, steps)
        # effective prior seen by the network (crop sampling changes class balance)
        stats.class_prior = ((counts + 1.0) / (counts.sum() + NUM_CLASSES)).tolist()

        if should_stop and should_stop():
            break
        def vreport(msg, frac, epoch=epoch):
            if progress:
                progress(f"Epoch {epoch}/{cfg.epochs}  validating {msg}", epoch / cfg.epochs)
        try:
            lps, tgts, val_loss = _posteriors(model, val_view, device, should_stop,
                                              lambda m, f: vreport(f"recording {m}", f))
            ms = _decode_and_score(lps, tgts, stats, [decoder], should_stop)
        except InterruptedError:
            break
        m = ms[0]
        sc = score_of(m)
        is_best = sc > best_score + 1e-4
        if is_best:
            best_score, best_epoch, stale = sc, epoch, 0
            best_post = (lps, tgts)
            save_segmenter_checkpoint(best_path, model, stats, decoder, config,
                                      {"epoch": epoch, "val_metrics": _jsonable(m)})
        else:
            stale += 1
        row = {"epoch": epoch, "train_loss": float(train_loss), "val_loss": float(val_loss),
               "val_overlap": float(m["overlap_rate"]), "val_macro_f1": float(m["macro_f1"]),
               "val_event_f1_50": float(m["event_f1_50"]), "score": float(sc), "best_epoch": int(best_epoch),
               "is_best": bool(is_best)}
        history.append(row)
        save_segmenter_checkpoint(os.path.join(run_dir, "last_model.pt"), model, stats, decoder, config, {
            "epoch": epoch, "global_step": global_step, "optimizer_state_dict": opt.state_dict(),
            "train_state": {"counts": counts.tolist(), "best_score": float(best_score), "best_epoch": int(best_epoch),
                            "stale": int(stale), "history": list(history)}})
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{m['overlap_rate']:.4f}", f"{m['macro_f1']:.4f}",
                                    f"{m['event_f1_50']:.4f}", f"{sc:.4f}", int(is_best)])
        if on_epoch:
            on_epoch(row)
        if cfg.patience and stale >= cfg.patience:
            say(f"Early stop: no validation improvement for {cfg.patience} epochs (best epoch {best_epoch}).")
            break

    if not os.path.isfile(best_path):
        if should_stop and should_stop():
            raise InterruptedError("Training stopped before the first validation; no checkpoint was saved.")
        raise RuntimeError("Training ended before the first validation; no checkpoint was saved.")

    model, stats, decoder, payload = load_segmenter_checkpoint(best_path, device)
    final_metrics = payload.get("val_metrics", {})
    results = None
    if cfg.calibrate_decoder and not (should_stop and should_stop()):
        grid = [DecoderConfig(duration_scale=d, prior_weight=p) for d in (0.5, 1.0, 1.5) for p in (0.0, 0.5, 1.0)]

        def creport(msg, frac):
            if progress:
                progress(f"Calibrating decoder: {msg}", frac)
        from .decoding import FAST_DECODER
        speed = "" if FAST_DECODER else " Install numba for ~25x faster decoding."
        t_cal = time.perf_counter()
        try:
            if cfg.calibrate_full:
                full_h = sum(len(u.frames) for u in val_units) * FRAME_SEC / 3600
                say(f"Calibrating the decoder on all validation data ({full_h:.1f} h, {len(grid)} settings).{speed}")
                results, _ = _validate(model, val_units, stats, grid, device, None, should_stop, creport)
            else:
                if best_post is None:     # e.g. resumed after the best epoch: recompute on the sample
                    lps, tgts, _ = _posteriors(model, val_view, device, should_stop,
                                               lambda m, f: creport(f"network {m}", f))
                    best_post = (lps, tgts)
                say(f"Calibrating the decoder on the {val_view_h:.1f} h validation sample "
                    f"({len(grid)} settings).{speed}")
                results = _decode_and_score(best_post[0], best_post[1], stats, grid, should_stop, creport)
            say(f"Calibration took {time.perf_counter() - t_cal:.1f} s")
        except InterruptedError:
            results = None
    if cfg.calibrate_decoder and results is not None and not (should_stop and should_stop()):
        j = int(np.argmax([score_of(r) for r in results]))
        decoder = grid[j]
        final_metrics = _jsonable(results[j])
        say(f"Decoder calibrated: min-duration scale {decoder.duration_scale}, prior weight {decoder.prior_weight} "
            f"(val overlap {results[j]['overlap_rate'] * 100:.1f}%, macro F1 {results[j]['macro_f1'] * 100:.1f}%)")
        save_segmenter_checkpoint(best_path, model, stats, decoder, config,
                                  {"epoch": payload.get("epoch"), "val_metrics": final_metrics})
        np.savez(os.path.join(run_dir, "metrics.val.npz"), **results[j])

    summary = {"run_dir": run_dir, "best_epoch": best_epoch, "best_score": best_score, "history": history,
               "val_metrics": final_metrics, "minutes": (time.perf_counter() - t_start) / 60}
    config.update({"best_epoch": best_epoch, "best_val_overlap": final_metrics.get("overlap_rate"),
                   "best_val_macro_f1": final_metrics.get("macro_f1"),
                   "best_val_event_f1_50": final_metrics.get("event_f1_50"),
                   "decoder_config": asdict(decoder)})
    with open(os.path.join(run_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return best_path, summary


def _jsonable(m: dict) -> dict:
    out = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out
