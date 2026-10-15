import os
import json
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PyQt6.QtCore import QThread, pyqtSignal

from .epg_io import EPGFileHandler, WAVEFORM_SPECS, IDX_TO_CODE
from .models import build_model, compute_grammar_transition_loss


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
    def __init__(
        self,
        windows_x: np.ndarray,
        windows_y: np.ndarray,
        arch: str = "context_unet",
        augment: bool = False
    ):
        self.x = windows_x.astype(np.float32)
        self.y = windows_y.astype(np.int64)
        self.arch = arch
        self.augment = augment

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sig = self.x[idx].copy()
        lbl = self.y[idx].copy()

        if self.augment:
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.08, 0.08)
            sig = sig * scale + shift

        sig_tensor = torch.from_numpy(sig).float().unsqueeze(0)

        if self.arch == "disco_cnn":
            vals, counts = np.unique(lbl, return_counts=True)
            maj_class = int(vals[np.argmax(counts)])
            return sig_tensor, torch.tensor(maj_class, dtype=torch.long)
        else:
            return sig_tensor, torch.from_numpy(lbl).long()


def _extract_windows_from_recordings(
    recs: List[PairedRecording],
    fs: int,
    window_samples: int,
    stride_samples: int
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []

    for rec in recs:
        pts = EPGFileHandler.load_ana(rec.ana_path)
        if len(pts) < 2:
            continue

        if len(rec.signal_paths) > 1 and rec.max_time_sec > 3650.0:
            _, v = EPGFileHandler.load_stitched_sequence(rec.signal_paths, fs=fs)
        else:
            _, v = EPGFileHandler.load_signal(rec.signal_paths[0], fs=fs)

        v_norm = (v - np.mean(v)) / (np.std(v) + 1e-6)
        dense_y = EPGFileHandler.points_to_dense_labels(pts, len(v_norm), fs=fs)

        n = len(v_norm)
        if n < window_samples:
            pad_len = window_samples - n
            v_norm = np.pad(v_norm, (0, pad_len))
            dense_y = np.pad(dense_y, (0, pad_len))
            n = window_samples

        for start in range(0, n - window_samples + 1, stride_samples):
            xs.append(v_norm[start:start + window_samples])
            ys.append(dense_y[start:start + window_samples])

    if not xs:
        raise ValueError("No valid signal windows could be extracted.")

    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def build_train_val_datasets(
    paired_list: List[PairedRecording],
    fs: int = 100,
    window_samples: int = 4096,
    stride_samples: int = 4096,
    val_fraction: float = 0.20,
    arch: str = "context_unet",
    seed: int = 42
) -> Tuple[EPGWindowDataset, EPGWindowDataset, np.ndarray, Dict[str, int]]:
    rng = np.random.default_rng(seed)

    if len(paired_list) >= 5:
        perm = rng.permutation(len(paired_list))
        n_val_recs = max(1, int(round(len(paired_list) * val_fraction)))
        val_recs = [paired_list[i] for i in perm[:n_val_recs]]
        train_recs = [paired_list[i] for i in perm[n_val_recs:]]
        X_train, Y_train = _extract_windows_from_recordings(train_recs, fs, window_samples, stride_samples)
        X_val, Y_val = _extract_windows_from_recordings(val_recs, fs, window_samples, stride_samples)
    else:
        X_all, Y_all = _extract_windows_from_recordings(paired_list, fs, window_samples, stride_samples)
        n_total = len(X_all)
        n_val = max(1, int(round(n_total * val_fraction)))
        n_train = max(1, n_total - n_val)
        X_train, Y_train = X_all[:n_train], Y_all[:n_train]
        X_val, Y_val = X_all[n_train:], Y_all[n_train:]

    class_counts = np.bincount(Y_train.ravel(), minlength=7).astype(np.float64)
    class_weights = np.zeros(7, dtype=np.float32)
    present_mask = class_counts > 0
    if np.any(present_mask):
        w_present = 1.0 / np.power(class_counts[present_mask], 0.35)
        w_present = w_present / np.mean(w_present)
        class_weights[present_mask] = w_present.astype(np.float32)
    else:
        class_weights[:] = 1.0

    class_summary: Dict[str, int] = {}
    for cls_idx in range(7):
        code = IDX_TO_CODE[cls_idx]
        name = WAVEFORM_SPECS[code]["name"]
        class_summary[name] = int(class_counts[cls_idx])

    train_ds = EPGWindowDataset(X_train, Y_train, arch=arch, augment=True)
    val_ds = EPGWindowDataset(X_val, Y_val, arch=arch, augment=False)

    return train_ds, val_ds, class_weights, class_summary


def compute_macro_f1_and_cm(preds: np.ndarray, targets: np.ndarray, num_classes: int = 7) -> Tuple[float, np.ndarray, np.ndarray]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    p_flat = preds.ravel()
    t_flat = targets.ravel()
    np.add.at(cm, (t_flat, p_flat), 1)

    f1_per_class = np.zeros(num_classes, dtype=np.float32)
    present_classes = 0
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        if cm[c, :].sum() > 0:
            present_classes += 1
            f1_per_class[c] = (2.0 * tp) / denom if denom > 0 else 0.0

    macro_f1 = float(f1_per_class.sum() / max(1, present_classes))
    return macro_f1, f1_per_class, cm


class TrainingWorkerThread(QThread):
    progress_updated = pyqtSignal(int, int, str)                       # (step, total, msg)
    live_batch_loss = pyqtSignal(float, float)                         # (fractional_epoch, ema_loss)
    epoch_completed = pyqtSignal(int, float, float, float, int, float) # (epoch, tr_loss, val_loss, val_f1, best_ep, best_val_loss)
    dataset_loaded_info = pyqtSignal(str)                              # (summary_log_text)
    training_finished = pyqtSignal(str, float, int, bool)              # (run_dir, best_val_loss, best_epoch, stopped_early)
    training_failed = pyqtSignal(str)                                  # (error_message)

    def __init__(
        self,
        data_dir: str,
        models_root_dir: str,
        run_name: str,
        arch: str = "context_unet",
        fs: int = 100,
        window_samples: int = 4096,
        val_split: float = 0.20,
        epochs: int = 25,
        batch_size: int = 16,
        lr: float = 1e-3,
        patience: int = 6,
        use_grammar_loss: bool = True
    ):
        super().__init__()
        self.data_dir = data_dir
        self.models_root_dir = models_root_dir
        self.run_name = run_name.strip() or "epg_model"
        self.arch = arch
        self.fs = fs
        self.window_samples = 1024 if arch == "disco_cnn" else window_samples
        self.val_split = val_split
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.use_grammar_loss = use_grammar_loss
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

            stride = self.window_samples if len(paired) >= 8 else max(512, self.window_samples // 2)

            train_ds, val_ds, class_weights, class_summary = build_train_val_datasets(
                paired_list=paired,
                fs=self.fs,
                window_samples=self.window_samples,
                stride_samples=stride,
                val_fraction=self.val_split,
                arch=self.arch
            )

            cls_str = ", ".join(f"{k}: {v:,}" for k, v in class_summary.items() if v > 0)
            self.dataset_loaded_info.emit(
                f"[Dataset Ready] {len(paired)} 8h recordings stitched -> "
                f"{len(train_ds)} train windows, {len(val_ds)} val windows.\n"
                f"[Train Sample Counts] {cls_str}"
            )

            timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
            safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in self.run_name)
            folder_name = f"{timestamp}.{self.arch}.{safe_name}.n={len(paired)}"
            run_dir = os.path.join(self.models_root_dir, folder_name)
            os.makedirs(run_dir, exist_ok=True)

            config = {
                "run_name": self.run_name,
                "folder_name": folder_name,
                "timestamp": timestamp,
                "architecture": self.arch,
                "sampling_rate_hz": self.fs,
                "window_samples": self.window_samples,
                "stride_samples": stride,
                "val_split": self.val_split,
                "epochs": self.epochs,
                "early_stop_patience": self.patience,
                "use_grammar_loss": self.use_grammar_loss,
                "batch_size": self.batch_size,
                "learning_rate": self.lr,
                "device": device,
                "num_paired_recordings": len(paired),
                "train_windows": len(train_ds),
                "val_windows": len(val_ds),
                "train_class_sample_counts": class_summary,
                "paired_recordings": [p.base_name for p in paired],
                "waveform_classes": {str(k): v["name"] for k, v in WAVEFORM_SPECS.items() if k != 12}
            }
            cfg_path = os.path.join(run_dir, "training_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)

            train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, drop_last=False)

            model = build_model(self.arch, num_classes=7).to(device)
            weight_tensor = torch.from_numpy(class_weights).to(device)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

            best_val_loss = float("inf")
            best_epoch = 1
            epochs_without_improvement = 0
            stopped_early_on_plateau = False

            log_csv_path = os.path.join(run_dir, "training_log.csv")
            with open(log_csv_path, "w", encoding="utf-8") as log_f:
                log_f.write("epoch,train_loss,val_loss,val_acc,val_macro_f1,is_best\n")

            ema_loss: Optional[float] = None

            for epoch in range(1, self.epochs + 1):
                if self._stop_requested:
                    break

                model.train()
                running_loss = 0.0
                total_batches = len(train_loader)

                for b_idx, (bx, by) in enumerate(train_loader, start=1):
                    if self._stop_requested:
                        break

                    bx = bx.to(device)
                    by = by.to(device)

                    optimizer.zero_grad()
                    logits = model(bx)
                    ce_loss = criterion(logits, by)

                    if self.arch != "disco_cnn" and logits.ndim == 3 and self.use_grammar_loss:
                        grammar_loss = compute_grammar_transition_loss(logits)
                        loss = ce_loss + grammar_loss
                    else:
                        loss = ce_loss

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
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
                            f"Live Loss: {ema_loss:.4f} | Best Val: {best_val_loss:.4f} (Ep {best_epoch})"
                        )

                scheduler.step()
                train_loss = running_loss / max(1, len(train_loader))

                model.eval()
                val_running_loss = 0.0
                all_preds = []
                all_targets = []

                with torch.no_grad():
                    for vx, vy in val_loader:
                        vx = vx.to(device)
                        vy = vy.to(device)
                        v_logits = model(vx)
                        v_loss = criterion(v_logits, vy)
                        val_running_loss += float(v_loss.item())

                        preds = torch.argmax(v_logits, dim=1).cpu().numpy()
                        all_preds.append(preds)
                        all_targets.append(vy.cpu().numpy())

                val_loss = val_running_loss / max(1, len(val_loader))
                preds_cat = np.concatenate(all_preds, axis=0)
                targets_cat = np.concatenate(all_targets, axis=0)
                val_acc = float(np.mean(preds_cat == targets_cat))
                val_f1, f1_per_cls, cm = compute_macro_f1_and_cm(preds_cat, targets_cat, num_classes=7)

                # Check if validation loss improved before plateau
                is_best = val_loss < (best_val_loss - 1e-4)
                if is_best:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                with open(log_csv_path, "a", encoding="utf-8") as log_f:
                    log_f.write(
                        f"{epoch},{train_loss:.5f},{val_loss:.5f},{val_acc:.4f},{val_f1:.4f},{int(is_best)}\n"
                    )

                ckpt_payload = {
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "arch": self.arch,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "val_loss": val_loss,
                    "val_macro_f1": val_f1
                }
                torch.save(ckpt_payload, os.path.join(run_dir, "last_model.pt"))

                if is_best:
                    config["best_epoch"] = best_epoch
                    config["best_val_loss"] = round(best_val_loss, 5)
                    config["best_val_macro_f1"] = round(val_f1, 4)
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(config, f, indent=2)

                    torch.save(ckpt_payload, os.path.join(run_dir, "best_model.pt"))
                    np.savez(
                        os.path.join(run_dir, "metrics.val.npz"),
                        confusion_matrix=cm,
                        f1_per_class=f1_per_cls,
                        val_macro_f1=val_f1,
                        val_accuracy=val_acc,
                        epoch=epoch
                    )

                self.epoch_completed.emit(epoch, train_loss, val_loss, val_f1, best_epoch, best_val_loss)

                # Trigger Early Stopping if plateau exceeds patience
                if self.patience > 0 and epochs_without_improvement >= self.patience:
                    stopped_early_on_plateau = True
                    self.dataset_loaded_info.emit(
                        f"[Early Stopping Triggered] Validation loss plateaued for {self.patience} epochs. "
                        f"Restored best_model.pt from Epoch {best_epoch} (Val Loss: {best_val_loss:.4f})."
                    )
                    break

            self.training_finished.emit(run_dir, best_val_loss, best_epoch, stopped_early_on_plateau)

        except Exception as exc:
            self.training_failed.emit(str(exc))