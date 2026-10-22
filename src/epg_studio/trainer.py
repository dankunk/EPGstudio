import os
import json
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PyQt6.QtCore import QThread, pyqtSignal

from .epg_io import EPGFileHandler, WAVEFORM_SPECS, IDX_TO_CODE
from .models import (
    build_model, load_trained_checkpoint, compute_grammar_transition_loss,
    robust_normalize_signal, viterbi_decode_epg
)
from .evaluation import evaluate_dense_predictions

ARCHITECTURE_DESCRIPTIONS: Dict[str, str] = {
    "spectral_zoom_net": (
        "MultiScaleSpectralEPGNet (Recommended): Decomposes signal into 8 frequency bands & envelopes "
        "(1-3.5Hz, 4-8.5Hz, 8.5-13Hz, 13-22Hz), processes Micro (0.1s), Meso (1s TCN), and Macro (5s BiGRU) "
        "zoom scales, and jointly predicts Waveform States + Transition Boundaries."
    ),
    "context_unet": (
        "ContextEPGNet: 4-channel physiological stem + 1D U-Net encoder/decoder with spatial skip dropout "
        "and a bottleneck Transformer Encoder."
    ),
    "unet1d": (
        "EPGUNet1D: Fast sample-level 1D U-Net encoder/decoder with residual group-norm blocks and "
        "spatial skip-connection dropout."
    ),
    "disco_cnn": (
        "DiscoCNN1D: Legacy baseline 1024-sample (10.24s) sliding-window CNN classifier."
    ),
}


@dataclass
class PairedRecording:
    base_name: str
    signal_paths: List[str]
    ana_path: str
    num_transitions: int
    max_time_sec: float


def discover_paired_recordings(data_dir: str) -> List[PairedRecording]:
    if not os.path.isdir(data_dir):
        return []

    files = os.listdir(data_dir)
    ana_files = sorted([f for f in files if f.lower().endswith(".ana")])
    paired: List[PairedRecording] = []

    for ana_fname in ana_files:
        base_name = os.path.splitext(ana_fname)[0]
        ana_full = os.path.join(data_dir, ana_fname)

        d01_candidates = [
            f for f in files
            if os.path.splitext(f)[0].lower() == base_name.lower()
            and os.path.splitext(f)[1].lower() in [".d01", ".csv", ".txt", ".dat", ".asc"]
        ]

        if not d01_candidates:
            continue

        primary_sig = os.path.join(data_dir, sorted(d01_candidates)[0])
        seq_paths, _, _ = EPGFileHandler.get_hourly_sequence(primary_sig)

        try:
            pts = EPGFileHandler.load_ana(ana_full)
            if len(pts) < 2:
                continue
            max_t = max((p.time_sec for p in pts), default=0.0)
            paired.append(
                PairedRecording(
                    base_name=base_name,
                    signal_paths=seq_paths,
                    ana_path=ana_full,
                    num_transitions=len(pts),
                    max_time_sec=max_t
                )
            )
        except Exception:
            continue

    return paired


class EPGWindowDataset(Dataset):
    """
    Returns `(sig_tensor, label_tensor, boundary_target_tensor)` for dual-head
    state + boundary training.
    """
    def __init__(
        self,
        chunks_x: List[np.ndarray],
        chunks_y: List[np.ndarray],
        window_samples: int = 12000,
        stride_samples: int = 6000,
        arch: str = "spectral_zoom_net",
        augment: bool = False
    ):
        self.chunks_x = chunks_x
        self.chunks_y = chunks_y
        self.window_samples = window_samples
        self.arch = arch
        self.augment = augment

        self.index_map: List[Tuple[int, int]] = []
        for c_idx, arr in enumerate(self.chunks_x):
            n = len(arr)
            if n <= window_samples:
                self.index_map.append((c_idx, 0))
            else:
                for s in range(0, n - window_samples + 1, stride_samples):
                    self.index_map.append((c_idx, s))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_idx, base_s = self.index_map[idx]
        x_arr = self.chunks_x[c_idx]
        y_arr = self.chunks_y[c_idx]
        n = len(x_arr)

        if self.augment and n > self.window_samples:
            max_jitter = min(3000, self.window_samples // 2)
            jitter = np.random.randint(-max_jitter, max_jitter + 1)
            s = int(np.clip(base_s + jitter, 0, n - self.window_samples))
        else:
            s = min(base_s, max(0, n - self.window_samples))

        sig = x_arr[s:s + self.window_samples].copy()
        lbl = y_arr[s:s + self.window_samples].copy()

        if len(sig) < self.window_samples:
            pad = self.window_samples - len(sig)
            sig = np.pad(sig, (0, pad))
            lbl = np.pad(lbl, (0, pad))

        if self.augment:
            scale = np.random.uniform(0.82, 1.20)
            shift = np.random.uniform(-0.25, 0.25)
            noise = np.random.normal(0.0, 0.025, size=sig.shape).astype(np.float32)
            sig = sig * scale + shift + noise

        # Build soft Gaussian-dilated transition boundary target (+/- 0.5s around true .ANA transitions)
        edges = (np.diff(lbl, prepend=lbl[0]) != 0).astype(np.float32)
        if np.any(edges > 0):
            # Convolve impulse transitions with a 1-second box/tent kernel so boundary head learns smooth onset peaks
            kernel = np.exp(-0.5 * (np.arange(-50, 51, dtype=np.float32) / 18.0) ** 2)
            bnd_target = np.clip(np.convolve(edges, kernel, mode="same"), 0.0, 1.0).astype(np.float32)
        else:
            bnd_target = np.zeros_like(edges, dtype=np.float32)

        sig_tensor = torch.from_numpy(sig).float().unsqueeze(0)
        bnd_tensor = torch.from_numpy(bnd_target).float()

        if self.arch == "disco_cnn":
            vals, counts = np.unique(lbl, return_counts=True)
            maj_class = int(vals[np.argmax(counts)])
            return sig_tensor, torch.tensor(maj_class, dtype=torch.long), bnd_tensor
        else:
            return sig_tensor, torch.from_numpy(lbl).long(), bnd_tensor


def build_train_val_datasets(
    paired_list: List[PairedRecording],
    fs: int = 100,
    window_samples: int = 12000,
    stride_samples: int = 6000,
    val_fraction: float = 0.20,
    arch: str = "spectral_zoom_net",
    class_weight_power: float = 0.25,
    split_mode: str = "contiguous_block",
    seed: int = 42
) -> Tuple[EPGWindowDataset, EPGWindowDataset, np.ndarray, Dict[str, int], List[str], List[str]]:
    rng = np.random.default_rng(seed)
    train_chunks_x: List[np.ndarray] = []
    train_chunks_y: List[np.ndarray] = []
    val_chunks_x: List[np.ndarray] = []
    val_chunks_y: List[np.ndarray] = []
    train_names: List[str] = []
    val_names: List[str] = []

    if split_mode == "recording_level" and len(paired_list) >= 5:
        perm = rng.permutation(len(paired_list))
        n_val_recs = max(1, int(round(len(paired_list) * val_fraction)))
        val_set = set(perm[:n_val_recs].tolist())
        for i, rec in enumerate(paired_list):
            pts = EPGFileHandler.load_ana(rec.ana_path)
            if len(pts) < 2:
                continue
            if len(rec.signal_paths) > 1 and rec.max_time_sec > 3650.0:
                _, v = EPGFileHandler.load_stitched_sequence(rec.signal_paths, fs=fs)
            else:
                _, v = EPGFileHandler.load_signal(rec.signal_paths[0], fs=fs)
            v_norm = robust_normalize_signal(v)
            dense_y = EPGFileHandler.points_to_dense_labels(pts, len(v_norm), fs=fs)
            if i in val_set:
                val_chunks_x.append(v_norm)
                val_chunks_y.append(dense_y)
                val_names.append(rec.base_name)
            else:
                train_chunks_x.append(v_norm)
                train_chunks_y.append(dense_y)
                train_names.append(rec.base_name)
    else:
        guard_samples = 60 * fs
        for rec_i, rec in enumerate(paired_list):
            pts = EPGFileHandler.load_ana(rec.ana_path)
            if len(pts) < 2:
                continue
            if len(rec.signal_paths) > 1 and rec.max_time_sec > 3650.0:
                _, v = EPGFileHandler.load_stitched_sequence(rec.signal_paths, fs=fs)
            else:
                _, v = EPGFileHandler.load_signal(rec.signal_paths[0], fs=fs)
            v_norm = robust_normalize_signal(v)
            dense_y = EPGFileHandler.points_to_dense_labels(pts, len(v_norm), fs=fs)

            n = len(v_norm)
            val_len = int(round(n * val_fraction))
            block_pos = (rec_i % 4) / 4.0
            val_start = int(round((n - val_len) * block_pos))
            val_end = val_start + val_len

            val_chunks_x.append(v_norm[val_start:val_end])
            val_chunks_y.append(dense_y[val_start:val_end])

            if val_start > (window_samples + guard_samples):
                train_chunks_x.append(v_norm[:val_start - guard_samples])
                train_chunks_y.append(dense_y[:val_start - guard_samples])
            if (n - val_end) > (window_samples + guard_samples):
                train_chunks_x.append(v_norm[val_end + guard_samples:])
                train_chunks_y.append(dense_y[val_end + guard_samples:])

            train_names.append(rec.base_name)
            val_names.append(rec.base_name)

    if not train_chunks_x or not val_chunks_x:
        raise ValueError("Could not extract valid training and validation chunks from the dataset.")

    all_train_y = np.concatenate(train_chunks_y, axis=0)
    class_counts = np.bincount(all_train_y, minlength=7).astype(np.float64)
    class_weights = np.zeros(7, dtype=np.float32)
    present_mask = class_counts > 0
    if np.any(present_mask) and class_weight_power > 0.0:
        w_present = 1.0 / np.power(class_counts[present_mask], class_weight_power)
        w_present = np.clip(w_present / np.mean(w_present), 0.35, 3.5)
        class_weights[present_mask] = w_present.astype(np.float32)
    else:
        class_weights[:] = 1.0

    class_summary: Dict[str, int] = {}
    for cls_idx in range(7):
        code = IDX_TO_CODE[cls_idx]
        name = WAVEFORM_SPECS[code]["name"]
        class_summary[name] = int(class_counts[cls_idx])

    train_ds = EPGWindowDataset(
        train_chunks_x, train_chunks_y, window_samples=window_samples,
        stride_samples=stride_samples, arch=arch, augment=True
    )
    val_ds = EPGWindowDataset(
        val_chunks_x, val_chunks_y, window_samples=window_samples,
        stride_samples=window_samples, arch=arch, augment=False
    )

    return train_ds, val_ds, class_weights, class_summary, train_names, val_names


def save_model_metadata_files(run_dir: str, config: Dict[str, Any]):
    """Writes both `training_config.json` and a structured `model_metadata.json` file."""
    cfg_path = os.path.join(run_dir, "training_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    arch = config.get("architecture", "spectral_zoom_net")
    if arch == "spectral_zoom_net":
        arch_specific = {
            "base_channels": config.get("base_channels"),
            "tcn_blocks": config.get("tcn_blocks"),
            "macro_dim": config.get("macro_dim"),
            "dropout": config.get("dropout"),
            "spectral_bands_hz": ["1.0-3.5", "4.0-8.5", "8.5-13.0", "13.0-22.0"],
            "zoom_resolutions_sec": [0.1, 1.0, 5.0]
        }
    elif arch == "context_unet":
        arch_specific = {
            "base_channels": config.get("base_channels"),
            "transformer_layers": config.get("transformer_layers"),
            "transformer_heads": config.get("transformer_heads"),
            "dropout": config.get("dropout")
        }
    elif arch == "unet1d":
        arch_specific = {
            "base_channels": config.get("base_channels"),
            "dropout": config.get("dropout")
        }
    else:
        arch_specific = {
            "base_channels": config.get("base_channels"),
            "window_samples": 1024,
            "dropout": config.get("dropout")
        }

    metadata = {
        "model_run_name": config.get("run_name"),
        "folder_name": config.get("folder_name"),
        "created_at": config.get("timestamp"),
        "experiment_notes": config.get("experiment_notes", ""),
        "resumed_from_checkpoint": config.get("resumed_from_checkpoint"),
        "architecture_summary": {
            "architecture_id": arch,
            "description": ARCHITECTURE_DESCRIPTIONS.get(arch, ""),
            "locked_architecture_parameters": arch_specific,
        },
        "training_hyperparameters": {
            "window_samples": config.get("window_samples"),
            "window_seconds": round(float(config.get("window_samples", 12000)) / float(config.get("sampling_rate_hz", 100)), 2),
            "stride_samples": config.get("stride_samples"),
            "batch_size": config.get("batch_size"),
            "learning_rate": config.get("learning_rate"),
            "weight_decay": config.get("weight_decay"),
            "lr_scheduler": config.get("lr_scheduler"),
            "class_weight_power": config.get("class_weight_power"),
            "use_grammar_loss": config.get("use_grammar_loss"),
            "grammar_loss_weight": config.get("grammar_loss_weight"),
            "checkpoint_selection_metric": config.get("checkpoint_metric", "combined_score")
        },
        "dataset_manifest": {
            "data_directory": config.get("data_dir"),
            "split_mode": config.get("split_mode"),
            "val_split": config.get("val_split"),
            "num_paired_recordings": config.get("num_paired_recordings"),
            "train_windows": config.get("train_windows"),
            "val_windows": config.get("val_windows"),
            "train_class_sample_counts": config.get("train_class_sample_counts")
        },
        "best_validation_results": {
            "best_epoch": config.get("best_epoch"),
            "best_val_loss": config.get("best_val_loss"),
            "best_val_overlap_rate_or": config.get("best_val_overlap_rate_or"),
            "best_val_mean_iou": config.get("best_val_mean_iou"),
            "best_val_macro_f1": config.get("best_val_macro_f1"),
            "best_val_event_f1_50": config.get("best_val_event_f1_50")
        }
    }
    meta_path = os.path.join(run_dir, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


class TrainingWorkerThread(QThread):
    progress_updated = pyqtSignal(int, int, str)
    live_batch_loss = pyqtSignal(float, float)
    epoch_completed = pyqtSignal(int, float, float, float, int, float)
    dataset_loaded_info = pyqtSignal(str)
    training_finished = pyqtSignal(str, float, int, bool, dict)
    training_failed = pyqtSignal(str)

    def __init__(
        self,
        data_dir: str,
        models_root_dir: str,
        run_name: str,
        arch: str = "spectral_zoom_net",
        fs: int = 100,
        window_samples: int = 12000,
        stride_samples: int = 6000,
        val_split: float = 0.20,
        split_mode: str = "contiguous_block",
        epochs: int = 30,
        batch_size: int = 12,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        patience: int = 8,
        base_channels: int = 32,
        tcn_blocks: int = 4,
        macro_dim: int = 64,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        dropout: float = 0.20,
        class_weight_power: float = 0.25,
        use_grammar_loss: bool = True,
        grammar_loss_weight: float = 0.25,
        lr_scheduler_type: str = "cosine",
        checkpoint_metric: str = "combined_score",
        resume_ckpt_path: Optional[str] = None,
        experiment_notes: str = "",
        seed: int = 42
    ):
        super().__init__()
        self.data_dir = data_dir
        self.models_root_dir = models_root_dir
        self.run_name = run_name.strip() or "epg_model"
        self.arch = arch
        self.fs = fs
        self.window_samples = 1024 if arch == "disco_cnn" else window_samples
        self.stride_samples = 1024 if arch == "disco_cnn" else stride_samples
        self.val_split = val_split
        self.split_mode = split_mode
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.base_channels = base_channels
        self.tcn_blocks = tcn_blocks
        self.macro_dim = macro_dim
        self.transformer_layers = transformer_layers
        self.transformer_heads = transformer_heads
        self.dropout = dropout
        self.class_weight_power = class_weight_power
        self.use_grammar_loss = use_grammar_loss
        self.grammar_loss_weight = grammar_loss_weight
        self.lr_scheduler_type = lr_scheduler_type
        self.checkpoint_metric = checkpoint_metric
        self.resume_ckpt_path = resume_ckpt_path
        self.experiment_notes = experiment_notes
        self.seed = seed
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            paired = discover_paired_recordings(self.data_dir)
            if not paired:
                self.training_failed.emit(
                    f"No valid paired recordings (.D0x/.csv + non-empty .ANA) found in:\n{self.data_dir}"
                )
                return

            # If resuming from an existing checkpoint, load its locked architecture geometry first
            resumed_model = None
            if self.resume_ckpt_path and os.path.isfile(self.resume_ckpt_path):
                resumed_model, resume_payload = load_trained_checkpoint(self.resume_ckpt_path, device=device)
                hp = resume_payload.get("resolved_hparams", {})
                self.arch = hp.get("arch", self.arch)
                self.base_channels = hp.get("base_ch", self.base_channels)
                self.tcn_blocks = hp.get("tcn_blocks", self.tcn_blocks)
                self.macro_dim = hp.get("macro_dim", self.macro_dim)
                self.transformer_layers = hp.get("num_layers", self.transformer_layers)
                self.transformer_heads = hp.get("nhead", self.transformer_heads)
                self.window_samples = 1024 if self.arch == "disco_cnn" else self.window_samples

            train_ds, val_ds, class_weights, class_summary, train_names, val_names = build_train_val_datasets(
                paired_list=paired,
                fs=self.fs,
                window_samples=self.window_samples,
                stride_samples=self.stride_samples,
                val_fraction=self.val_split,
                arch=self.arch,
                class_weight_power=self.class_weight_power,
                split_mode=self.split_mode,
                seed=self.seed
            )

            cls_str = ", ".join(f"{k}: {v:,}" for k, v in class_summary.items() if v > 0)
            resume_note = f" (Resumed from {os.path.basename(os.path.dirname(self.resume_ckpt_path))})" if resumed_model else ""
            self.dataset_loaded_info.emit(
                f"[Dataset Ready{resume_note}] {len(paired)} recordings -> "
                f"{len(train_ds)} dynamic train windows ({self.window_samples / self.fs:.0f}s each), "
                f"{len(val_ds)} val windows.\n"
                f"[Train Sample Counts] {cls_str}"
            )

            timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
            safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in self.run_name)
            folder_name = f"{timestamp}.{self.arch}.{safe_name}.n={len(paired)}"
            run_dir = os.path.join(self.models_root_dir, folder_name)
            os.makedirs(run_dir, exist_ok=True)

            config: Dict[str, Any] = {
                "run_name": self.run_name,
                "folder_name": folder_name,
                "timestamp": timestamp,
                "experiment_notes": self.experiment_notes,
                "resumed_from_checkpoint": self.resume_ckpt_path if resumed_model else None,
                "data_dir": self.data_dir,
                "architecture": self.arch,
                "in_channels": 8 if self.arch == "spectral_zoom_net" else 4,
                "base_channels": self.base_channels,
                "tcn_blocks": self.tcn_blocks,
                "macro_dim": self.macro_dim,
                "transformer_layers": self.transformer_layers,
                "transformer_heads": self.transformer_heads,
                "dropout": self.dropout,
                "sampling_rate_hz": self.fs,
                "window_samples": self.window_samples,
                "stride_samples": self.stride_samples,
                "val_split": self.val_split,
                "split_mode": self.split_mode,
                "random_seed": self.seed,
                "epochs": self.epochs,
                "early_stop_patience": self.patience,
                "checkpoint_metric": self.checkpoint_metric,
                "batch_size": self.batch_size,
                "learning_rate": self.lr,
                "weight_decay": self.weight_decay,
                "lr_scheduler": self.lr_scheduler_type,
                "class_weight_power": self.class_weight_power,
                "use_grammar_loss": self.use_grammar_loss,
                "grammar_loss_weight": self.grammar_loss_weight,
                "device": device,
                "num_paired_recordings": len(paired),
                "train_windows": len(train_ds),
                "val_windows": len(val_ds),
                "train_class_sample_counts": class_summary,
                "train_recordings": train_names,
                "val_recordings": val_names,
                "paired_recordings": [p.base_name for p in paired],
                "waveform_classes": {str(k): v["name"] for k, v in WAVEFORM_SPECS.items() if k != 12}
            }
            save_model_metadata_files(run_dir, config)

            train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, drop_last=False)

            if resumed_model is not None:
                model = resumed_model.to(device)
            else:
                model = build_model(
                    arch=self.arch,
                    num_classes=7,
                    base_ch=self.base_channels,
                    nhead=self.transformer_heads,
                    num_layers=self.transformer_layers,
                    tcn_blocks=self.tcn_blocks,
                    macro_dim=self.macro_dim,
                    dropout=self.dropout,
                    in_channels=4
                ).to(device)

            has_dual_head = hasattr(model, "forward_dual")
            weight_tensor = torch.from_numpy(class_weights).to(device)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.04)
            bnd_pos_weight = torch.tensor([6.0], device=device)
            bnd_criterion = nn.BCEWithLogitsLoss(pos_weight=bnd_pos_weight)

            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

            warmup_epochs = 1 if resumed_model is not None else min(3, max(1, self.epochs // 6))
            if self.lr_scheduler_type == "cosine":
                main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, self.epochs - warmup_epochs), eta_min=self.lr * 0.05
                )
            elif self.lr_scheduler_type == "plateau":
                main_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
            elif self.lr_scheduler_type == "step":
                main_sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, self.epochs // 3), gamma=0.5)
            else:
                main_sched = None

            best_val_loss = float("inf")
            best_combined_score = -1.0
            best_epoch = 1
            epochs_without_improvement = 0
            stopped_early_on_plateau = False
            best_eval_metrics: Dict = {}

            log_csv_path = os.path.join(run_dir, "training_log.csv")
            with open(log_csv_path, "w", encoding="utf-8") as log_f:
                log_f.write("epoch,train_loss,val_loss,val_or,val_miou,val_macro_f1,val_event_f1_50,is_best\n")

            ema_loss: Optional[float] = None

            for epoch in range(1, self.epochs + 1):
                if self._stop_requested:
                    break

                if epoch <= warmup_epochs:
                    warm_lr = self.lr * (epoch / float(warmup_epochs))
                    for pg in optimizer.param_groups:
                        pg["lr"] = warm_lr

                model.train()
                running_loss = 0.0
                total_batches = len(train_loader)
                gram_ramp = min(1.0, epoch / 4.0)

                for b_idx, (bx, by, b_bnd) in enumerate(train_loader, start=1):
                    if self._stop_requested:
                        break

                    bx = bx.to(device)
                    by = by.to(device)
                    b_bnd = b_bnd.to(device)

                    optimizer.zero_grad()
                    if has_dual_head:
                        logits, bnd_logits = model.forward_dual(bx)
                        ce_loss = criterion(logits, by)
                        bnd_loss = bnd_criterion(bnd_logits, b_bnd)
                        loss = ce_loss + 0.25 * bnd_loss
                    else:
                        logits = model(bx)
                        loss = criterion(logits, by)

                    if self.arch != "disco_cnn" and logits.ndim == 3 and self.use_grammar_loss:
                        grammar_loss = compute_grammar_transition_loss(
                            logits, grammar_weight=self.grammar_loss_weight * gram_ramp
                        )
                        loss = loss + grammar_loss

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                    optimizer.step()

                    b_loss = float(loss.item())
                    running_loss += b_loss
                    ema_loss = b_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * b_loss)

                    if b_idx % 10 == 0 or b_idx == total_batches:
                        frac_epoch = (epoch - 1) + (b_idx / float(total_batches))
                        self.live_batch_loss.emit(frac_epoch, float(ema_loss))
                        self.progress_updated.emit(
                            b_idx,
                            total_batches,
                            f"Epoch {epoch}/{self.epochs} [Batch {b_idx}/{total_batches}] "
                            f"Live Loss: {ema_loss:.4f} | Best Checkpoint: Ep {best_epoch}"
                        )

                train_loss = running_loss / max(1, len(train_loader))

                # Validation Evaluation (with Duration-Prior Viterbi & Bout Consolidation)
                model.eval()
                val_running_loss = 0.0
                all_preds = []
                all_targets = []

                with torch.no_grad():
                    for vx, vy, v_bnd in val_loader:
                        vx = vx.to(device)
                        vy = vy.to(device)
                        v_bnd = v_bnd.to(device)

                        if has_dual_head:
                            v_logits, v_bnd_logits = model.forward_dual(vx)
                            v_loss = criterion(v_logits, vy) + 0.25 * bnd_criterion(v_bnd_logits, v_bnd)
                            v_lp = F.log_softmax(v_logits, dim=1).cpu().numpy()
                            v_bp = torch.sigmoid(v_bnd_logits).cpu().numpy()
                        else:
                            v_logits = model(vx)
                            v_loss = criterion(v_logits, vy)
                            v_lp = F.log_softmax(v_logits, dim=1).cpu().numpy() if v_logits.ndim == 3 else None
                            v_bp = None

                        val_running_loss += float(v_loss.item())

                        if self.arch == "disco_cnn" or v_lp is None:
                            preds = torch.argmax(v_logits, dim=1).cpu().numpy()
                        else:
                            batch_preds = []
                            for i_w in range(len(v_lp)):
                                vit_p = viterbi_decode_epg(
                                    v_lp[i_w],
                                    boundary_probs=v_bp[i_w] if v_bp is not None else None,
                                    fs=self.fs
                                )
                                cons_p = EPGFileHandler.consolidate_dense_predictions(
                                    vit_p, fs=self.fs, min_duration_sec=2.0
                                )
                                batch_preds.append(cons_p)
                            preds = np.stack(batch_preds, axis=0)

                        all_preds.append(preds)
                        all_targets.append(vy.cpu().numpy())

                val_loss = val_running_loss / max(1, len(val_loader))
                if epoch > warmup_epochs and main_sched is not None:
                    if self.lr_scheduler_type == "plateau":
                        main_sched.step(val_loss)
                    else:
                        main_sched.step()

                preds_cat = np.concatenate(all_preds, axis=0)
                targets_cat = np.concatenate(all_targets, axis=0)
                eval_dict = evaluate_dense_predictions(preds_cat, targets_cat, fs=self.fs)

                val_or = float(eval_dict["overlap_rate_or"])
                val_miou = float(eval_dict["mean_iou"])
                val_f1 = float(eval_dict["macro_f1"])
                val_ev50 = float(eval_dict["event_f1_50"])

                # Combined Segmentation Score weights sample IoU, Macro F1, and Bout Event F1@50
                combined_score = 0.40 * val_miou + 0.35 * val_f1 + 0.25 * val_ev50

                if self.checkpoint_metric == "val_loss":
                    is_best = val_loss < (best_val_loss - 1e-4)
                else:
                    is_best = combined_score > (best_combined_score + 5e-4)

                if is_best:
                    best_val_loss = min(best_val_loss, val_loss)
                    best_combined_score = max(best_combined_score, combined_score)
                    best_epoch = epoch
                    epochs_without_improvement = 0
                    best_eval_metrics = eval_dict
                else:
                    epochs_without_improvement += 1

                with open(log_csv_path, "a", encoding="utf-8") as log_f:
                    log_f.write(
                        f"{epoch},{train_loss:.5f},{val_loss:.5f},{val_or:.4f},"
                        f"{val_miou:.4f},{val_f1:.4f},{val_ev50:.4f},{int(is_best)}\n"
                    )

                ckpt_payload = {
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "arch": self.arch,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "val_loss": val_loss,
                    "val_macro_f1": val_f1,
                    "val_overlap_rate_or": val_or,
                    "val_event_f1_50": val_ev50
                }
                torch.save(ckpt_payload, os.path.join(run_dir, "last_model.pt"))

                if is_best:
                    config["best_epoch"] = best_epoch
                    config["best_val_loss"] = round(val_loss, 5)
                    config["best_val_macro_f1"] = round(val_f1, 4)
                    config["best_val_overlap_rate_or"] = round(val_or, 4)
                    config["best_val_mean_iou"] = round(val_miou, 4)
                    config["best_val_event_f1_50"] = round(val_ev50, 4)
                    save_model_metadata_files(run_dir, config)

                    torch.save(ckpt_payload, os.path.join(run_dir, "best_model.pt"))
                    np.savez(os.path.join(run_dir, "metrics.val.npz"), **eval_dict)

                self.epoch_completed.emit(epoch, train_loss, val_loss, val_f1, best_epoch, config.get("best_val_loss", val_loss))

                if self.patience > 0 and epochs_without_improvement >= self.patience:
                    stopped_early_on_plateau = True
                    self.dataset_loaded_info.emit(
                        f"[Early Stopping Triggered] Validation metric plateaued for {self.patience} epochs. "
                        f"Restored best_model.pt from Epoch {best_epoch}."
                    )
                    break

            self.training_finished.emit(run_dir, best_val_loss, best_epoch, stopped_early_on_plateau, best_eval_metrics)

        except Exception as exc:
            self.training_failed.emit(str(exc))