"""
Faithful port of the DiscoEPG (HySonLab/ML4Insects) sliding-window pipeline.

Reference: Dinh et al. 2025, PLOS ONE 20(4): e0319484, and the DiscoEPG package
(``package/DiscoEPG``). Function and parameter names, label maps, preprocessing,
window generation, network layouts, training loop and the segmentation/overlap
procedure follow the reference code. Model parameter names are identical, so
state dicts are interchangeable, and pickled DiscoEPG checkpoints
(``torch.save(model)``) can be loaded directly.

Deliberate deviations, each fixing a crash or an indexing bug in the reference:
  1. Hourly files are concatenated in hour order (the reference used unsorted glob).
  2. Short segments at the very start of a recording are not wrapped around to the
     end of the array by negative indexing; the window is clamped to the start.
  3. ``wavelet`` features work on single windows (the reference indexed ``d1.shape[1]``
     on a 1-D array and crashed).
  4. Training windows whose label has no model class (e.g. E1e, code 3) are skipped
     instead of becoming NaN labels.
  5. MLP models train without the unsqueeze NameError the reference raised.
  6. The overlap rate is computed over the overlapping length when the .ANA does not
     cover exactly the recording (the reference raised a shape error).
  7. EarlyStopper checks strict improvement (validation_loss < min_validation_loss - min_delta)
     rather than abs(validation_loss - min_validation_loss) > min_delta.
  8. train_validation_test_split uses r_val / (r_train + r_val) rather than r_val / r_train,
     validates split ratios, and ensures int64 index dtypes on empty fallback splits.
  9. ResNet computes block2/block3 layer-norm widths dynamically instead of hardcoding 252/126
     and guards non-positive pooled feature sizes.
 10. CNN2D computes conv2 output width using self.conv2 (not self.conv1) and guards
     non-positive pooled feature sizes; minmax_scale/scoring guard empty arrays and to_ana
     accepts an explicit sampling rate fs.

Attribution & License:
  Adapted from DiscoEPG (https://github.com/HySonLab/ML4Insects),
  Copyright (c) 2024 HySonLab, licensed under the MIT License.
"""
from __future__ import annotations

import sys
import time
import types
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .epg_io import AnnotationPoint, Recording

# ============================= Label map (datahelper.py) =============================
waveform_labels = ["NP", "C", "E1", "E2", "F", "G", "pd"]
ana_labels = [1, 2, 4, 5, 6, 7, 8]
encoded_labels = [0, 1, 2, 3, 4, 5, 6]
LABEL_TO_ID = dict(zip(ana_labels, encoded_labels))
ID_TO_LABEL = dict(zip(encoded_labels, ana_labels))

VALID_COMBOS: Dict[str, Tuple[str, ...]] = {
    "mlp": ("raw", "fft"),
    "cnn1d": ("raw", "fft"),
    "resnet": ("raw",),
    "cnn2d": ("spectrogram",),
}
ARCH_LABELS = {"resnet": "ResNet", "cnn1d": "CNN1D", "mlp": "MLP", "cnn2d": "CNN2D"}


# ============================= ANA handling =============================

def ana_table(points: Sequence[AnnotationPoint]) -> Tuple[np.ndarray, np.ndarray]:
    """``read_signal`` ANA handling: keep (label, time), drop labels 9/10/11,
    drop duplicate times (keep first). Returns (labels, times). User-defined codes
    outside the reference set follow their training label from the waveform
    registry (e.g. pathway A/B mapped to C)."""
    from .epg_io import CLASS_TO_CODE, LABEL_CONTINUE, label_rule
    labels, times, seen = [], [], set()
    for p in points:
        if p.code in (9, 10, 11):
            continue
        code = int(p.code)
        if code not in (1, 2, 3, 4, 5, 6, 7, 8, 12, 99):
            # user-defined code (not in the reference): follow its training label
            r = label_rule(code)
            if r == LABEL_CONTINUE:
                continue
            if r >= 0:
                p = AnnotationPoint(CLASS_TO_CODE[r], p.time_sec, p.voltage)
        if p.time_sec in seen:
            continue
        seen.add(p.time_sec)
        labels.append(int(p.code))
        times.append(float(p.time_sec))
    return np.asarray(labels, dtype=np.int64), np.asarray(times, dtype=np.float64)


def _ana_sample_times(times: np.ndarray, fs: float = 100.0) -> np.ndarray:
    # ana['time'].apply(lambda x: int(x*fs)) : truncation toward zero
    return np.array([int(t * fs) for t in times], dtype=np.int64)


def dense_labels_from_ana(labels: np.ndarray, times: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """Test-mode dense labels: label_i repeated (t_{i+1} - t_i) samples, mapped to
    encoded ids. Unmapped codes become -1 (they count as mismatches, as NaN did)."""
    t = _ana_sample_times(times, fs=fs)
    parts = [np.full(max(0, int(t[i + 1] - t[i])), LABEL_TO_ID.get(int(labels[i]), -1), dtype=np.int64)
             for i in range(len(labels) - 1)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


# ============================= Preprocessing (augmentation.py) =============================

def quantile_filter(wave_array: np.ndarray, k: float = 1.5, frame_length: int = 10, sr: int = 100) -> np.ndarray:
    out = wave_array.copy()
    n = frame_length * sr
    for i in range(len(wave_array) // n):
        w = out[i * n:(i + 1) * n]
        q1, q3 = np.quantile(w, 0.25), np.quantile(w, 0.75)
        iqr = abs(q1 - q3)
        out[i * n:(i + 1) * n] = np.clip(w, q1 - k * iqr, q3 + k * iqr)
    return out


def minmax_scale(x: np.ndarray) -> np.ndarray:
    """sklearn MinMaxScaler().fit_transform(x.reshape(-1, 1)).squeeze(1)."""
    x = np.asarray(x)
    if x.size == 0:
        return x.astype(np.float32, copy=False)
    dmin, dmax = np.nanmin(x), np.nanmax(x)
    rng = dmax - dmin
    if not np.isfinite(rng) or rng == 0:
        rng = 1.0
    if not np.isfinite(dmin):
        dmin = 0.0
    scale = 1.0 / rng
    return (x * scale + (0.0 - dmin * scale)).astype(x.dtype, copy=False)


# ============================= Features (datagenerator.py) =============================

def _hann_periodic(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)


def _stft_mag(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """|librosa.stft(x, n_fft, hop_length=hop, center=False)| (hann window)."""
    win = _hann_periodic(n_fft)
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * win[None, :]
    return np.abs(np.fft.rfft(frames, axis=-1)).T.astype(np.float32)  # (freq, frames)


def _amplitude_to_db_refmax(S: np.ndarray, amin: float = 1e-5, top_db: float = 80.0) -> np.ndarray:
    mag = np.abs(S)
    ref = np.max(mag)
    power = mag ** 2
    log_spec = 10.0 * np.log10(np.maximum(amin ** 2, power)) - 10.0 * np.log10(np.maximum(amin ** 2, ref ** 2))
    return np.maximum(log_spec, log_spec.max() - top_db).astype(np.float32)


def _interp_hold(array: np.ndarray, n_interp: int) -> np.ndarray:
    return np.interp(np.arange(0, n_interp), np.arange(0, len(array)), array)


def extract_features(window: np.ndarray, method: str, window_size: int) -> np.ndarray:
    if method == "raw":
        return window
    if method == "fft":
        return _stft_mag(window, window_size, window_size)[:, 0] / np.sqrt(window_size)
    if method == "spectrogram":
        return _amplitude_to_db_refmax(_stft_mag(window, 128, 14) / np.sqrt(window_size))
    if method == "wavelet":
        import pywt
        a3, d3, d2, d1 = pywt.wavedec(window, "sym4", level=3)
        n = len(d1)
        return np.stack([_interp_hold(a3, n), _interp_hold(d3, n), _interp_hold(d2, n), d1]).astype(np.float32)
    raise ValueError(f"Unknown feature method '{method}'")


def preprocess(recording: np.ndarray, outlier_filter: bool, scale: bool) -> np.ndarray:
    rec = np.asarray(recording, dtype=np.float32)
    if outlier_filter:
        rec = quantile_filter(rec)
    if scale:
        rec = minmax_scale(rec)
    return rec


def generate_windows_train(recording: np.ndarray, labels: np.ndarray, times: np.ndarray,
                           window_size: int, hop_length: int, method: str = "raw",
                           outlier_filter: bool = False, scale: bool = True,
                           enrich: bool = True, fs: float = 100.0) -> Tuple[np.ndarray, np.ndarray]:
    rec = preprocess(recording, outlier_filter, scale)
    t = _ana_sample_times(times, fs=fs)
    d, l = [], []
    for i in range(len(labels) - 1):
        start, end = int(t[i]), int(t[i + 1])
        wave_type = int(labels[i])
        hop = hop_length
        if end - start <= window_size:
            mid = (start + end) // 2
            start, end = mid - window_size // 2, mid + window_size // 2
            if enrich:
                hop = 128
            if start < 0:                       # deviation 2
                start, end = 0, window_size
        if wave_type not in LABEL_TO_ID:        # deviation 4
            continue
        n_window = ((end - start) - window_size) // hop + 1
        for k in range(n_window):
            s = start + k * hop
            if s + window_size > len(rec):
                break
            d.append(extract_features(rec[s:s + window_size], method, window_size))
            l.append(LABEL_TO_ID[wave_type])
    if not d:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(d).astype(np.float32), np.asarray(l, dtype=np.int64)


def generate_windows_test(recording: np.ndarray, window_size: int, hop_length: int, method: str = "raw",
                          outlier_filter: bool = False, scale: bool = True) -> np.ndarray:
    rec = preprocess(recording, outlier_filter, scale)
    n_windows = (len(rec) - window_size) // hop_length + 1
    if n_windows <= 0:
        return np.zeros((0,), dtype=np.float32)
    return np.stack([extract_features(rec[i * hop_length:i * hop_length + window_size], method, window_size)
                     for i in range(n_windows)]).astype(np.float32)


# ============================= Networks (models/NN) =============================

def compute_size(input_size, conv_layer):
    kernel_size = conv_layer.kernel_size[0]
    dilation = conv_layer.dilation[0]
    stride = conv_layer.stride[0]
    padding = conv_layer.padding[0]
    return int((input_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1)


class MLP(nn.Module):
    def __init__(self, input_size=513, n_class=7, hid_1=256, hid_2=128):
        torch.manual_seed(28)
        super().__init__()
        self.input_size = input_size
        self.__type__ = "mlp"
        self.__arch__ = "mlp"
        self.__version__ = "baseline"
        self.fc1 = nn.Linear(input_size, hid_1)
        self.fc2 = nn.Linear(hid_1, hid_2)
        self.fc3 = nn.Linear(hid_2, n_class)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.3)
        self.init_weights = False

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return F.log_softmax(x, -1)


class CNN1D(nn.Module):
    def __init__(self, input_size=1024, in_channels=1, out_channels=64, kernel_size=9, n_class=7):
        torch.manual_seed(28)
        super().__init__()
        self.__type__ = "cnn"
        self.__arch__ = "cnn1d"
        self.__version__ = "baseline"
        self.conv1 = nn.Conv1d(in_channels, out_channels=out_channels, kernel_size=kernel_size, dilation=3, stride=2)
        layer1_shape = compute_size(input_size, self.conv1)
        if layer1_shape <= 0:
            raise ValueError(f"CNN1D input_size={input_size} is too small after conv1 (out_size={layer1_shape})")
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, 2 * out_channels, kernel_size=kernel_size, dilation=3, stride=2)
        layer2_shape = compute_size(layer1_shape, self.conv2)
        if layer2_shape <= 0:
            raise ValueError(f"CNN1D input_size={input_size} is too small after conv2 (out_size={layer2_shape})")
        self.norm2 = nn.BatchNorm1d(2 * out_channels)
        self.conv3 = nn.Conv1d(2 * out_channels, out_channels, kernel_size=kernel_size, dilation=3, stride=2)
        layer3_shape = compute_size(layer2_shape, self.conv3)
        if layer3_shape <= 0 or layer3_shape // 3 <= 0:
            raise ValueError(f"CNN1D input_size={input_size} is too small after conv3+pool (out_size={layer3_shape // 3})")
        self.norm3 = nn.BatchNorm1d(out_channels)
        self.pool = nn.AvgPool1d(kernel_size=3)
        self.actv = nn.ReLU()
        flatten_shape = self.conv3.out_channels * (layer3_shape // 3)
        self.fc = nn.Linear(flatten_shape, n_class)
        self.dropout = nn.Dropout(0.5)
        self.init_weights = False

    def forward(self, x):
        x = self.norm1(self.actv(self.conv1(x)))
        x = self.norm2(self.actv(self.conv2(x)))
        x = self.norm3(self.actv(self.conv3(x)))
        x = self.pool(x).flatten(1)
        x = self.fc(self.dropout(x))
        return F.log_softmax(x, -1)


class ResNetBlock(nn.Module):
    def __init__(self, input_size, in_channels, filter, kernel):
        if input_size <= 0:
            raise ValueError(f"ResNetBlock input_size must be positive, got {input_size}")
        super().__init__()
        self.__type__ = "cnn"
        self.conv1 = nn.Conv1d(in_channels, filter, kernel_size=kernel, padding=kernel // 2)
        out_size = compute_size(input_size, self.conv1)
        self.conv2 = nn.Conv1d(filter, filter, kernel_size=kernel, padding=kernel // 2)
        out_size = compute_size(out_size, self.conv2)
        self.conv3 = nn.Conv1d(filter, filter, kernel_size=kernel, padding=kernel // 2)
        out_size = compute_size(out_size, self.conv3)
        self.norm = nn.LayerNorm([filter, input_size])
        self.actv = nn.ReLU()
        self.init_weights = False
        self.out_size = out_size

    def forward(self, x):
        residual = self.conv1(x)
        x = self.actv(residual)
        x = self.actv(self.conv2(x))
        x = self.actv(self.conv3(x))
        return self.norm(x + residual)


class ResNet(nn.Module):
    def __init__(self, input_size, n_class=7, in_channels: int = 1):
        torch.manual_seed(28)
        super().__init__()
        self.__type__ = "cnn"
        self.__arch__ = "ResNet"
        self.__version__ = "baseline"
        self.conv = nn.Conv1d(in_channels, 64, 15)
        self.pool0 = nn.MaxPool1d(kernel_size=2)
        out_size = compute_size(input_size, self.conv) // 2
        if out_size <= 0:
            raise ValueError(f"ResNet input_size={input_size} is too small after conv+pool0 (out_size={out_size})")
        self.block1 = ResNetBlock(out_size, 64, 64, 5)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        out_size = out_size // 2
        if out_size <= 0:
            raise ValueError(f"ResNet input_size={input_size} is too small after pool1 (out_size={out_size})")
        self.block2 = ResNetBlock(out_size, 64, 128, 5)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        out_size = out_size // 2
        if out_size <= 0:
            raise ValueError(f"ResNet input_size={input_size} is too small after pool2 (out_size={out_size})")
        self.block3 = ResNetBlock(out_size, 128, 128, 5)
        self.final_pool = nn.MaxPool1d(kernel_size=2)
        out_size = out_size // 2
        if out_size <= 0:
            raise ValueError(f"ResNet input_size={input_size} is too small after final_pool (out_size={out_size})")
        self.fc = nn.Linear(128 * out_size, n_class)
        self.dropout = nn.Dropout(0.3)
        self.init_weights = True
        self.init_weight()

    def init_weight(self):
        for block in (self.block1, self.block2, self.block3):
            for layer in block.children():
                if isinstance(layer, (nn.Linear, nn.Conv1d)):
                    layer.weight = nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    layer.bias = nn.init.zeros_(layer.bias)
                elif isinstance(layer, nn.BatchNorm1d):
                    layer.weight.data.fill_(1.0)
                    layer.bias.data.fill_(0.0)
        self.fc.weight = nn.init.kaiming_normal_(self.fc.weight, nonlinearity="relu")

    def forward(self, x):
        x = self.pool0(self.conv(x))
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.final_pool(self.block3(x))
        x = self.fc(self.dropout(x.flatten(1)))
        return F.log_softmax(x, -1)


class CNN2D(nn.Module):
    def __init__(self, input_size: int | Tuple[int, int], n_class=7, in_channels: int = 1):
        torch.manual_seed(28)
        super().__init__()
        self.__type__ = "cnn"
        self.__arch__ = "cnn2d"
        self.__version__ = "baseline"
        if isinstance(input_size, (tuple, list)):
            if len(input_size) != 2:
                raise ValueError(f"CNN2D input_size tuple must have length 2, got {input_size!r}")
            h_in, w_in = int(input_size[0]), int(input_size[1])
        else:
            h_in = w_in = int(input_size)
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        out_h = compute_size(h_in, self.conv1) // 2
        out_w = compute_size(w_in, self.conv1) // 2
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"CNN2D input_size={input_size} is too small after conv1+pool (out=({out_h}, {out_w}))")
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=1)
        out_h = compute_size(out_h, self.conv2) // 2
        out_w = compute_size(out_w, self.conv2) // 2
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"CNN2D input_size={input_size} is too small after conv2+pool (out=({out_h}, {out_w}))")
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(16 * out_h * out_w, 256)
        self.fc2 = nn.Linear(256, n_class)
        self.init_weights = False

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.dropout1(x.flatten(1))
        x = self.dropout2(self.relu(self.fc1(x)))
        return F.log_softmax(self.fc2(x), -1)


def get_model(arch: str, method: str, window_size: int = 1024) -> nn.Module:
    if arch not in VALID_COMBOS or method not in VALID_COMBOS[arch]:
        raise ValueError(f"DiscoEPG does not support arch '{arch}' with features '{method}'")
    if arch == "cnn2d":
        if window_size < 128:
            raise ValueError(f"CNN2D spectrogram requires window_size >= 128, got {window_size}")
        n_frames = 1 + (window_size - 128) // 14
        return CNN2D(input_size=65 if n_frames == 65 else (65, n_frames))
    input_size = window_size if method == "raw" else (window_size // 2 + 1)
    return {"mlp": MLP, "cnn1d": CNN1D, "resnet": ResNet}[arch](input_size=input_size)


def model_input(model: nn.Module, x: torch.Tensor, method: str) -> torch.Tensor:
    if getattr(model, "__type__", "") == "cnn" and method != "wavelet":
        return x.unsqueeze(1)
    return x


# ============================= Loading reference checkpoints =============================

@contextmanager
def _discoepg_aliases():
    """Make ``torch.load`` resolve DiscoEPG class paths to the classes above."""
    try:
        import DiscoEPG  # noqa: F401  (real package installed: nothing to alias)
        yield
        return
    except Exception:
        pass
    names = {
        "DiscoEPG": {}, "DiscoEPG.models": {}, "DiscoEPG.models.NN": {},
        "DiscoEPG.models.NN.CNN1D": {"CNN1D": CNN1D, "compute_size": compute_size},
        "DiscoEPG.models.NN.CNN2D": {"CNN2D": CNN2D, "compute_size": compute_size},
        "DiscoEPG.models.NN.ResNet": {"ResNet": ResNet, "ResNetBlock": ResNetBlock, "compute_size": compute_size},
        "DiscoEPG.models.NN.MLP": {"MLP": MLP},
    }
    added = []
    for name, attrs in names.items():
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        added.append(name)
    try:
        yield
    finally:
        for name in added:
            sys.modules.pop(name, None)


def guess_method(model: nn.Module) -> str:
    arch = getattr(model, "__arch__", "").lower()
    if arch == "cnn2d":
        return "spectrogram"
    if arch == "mlp":
        return "raw" if getattr(model, "input_size", 1024) == 1024 else "fft"
    if arch == "cnn1d":
        return "raw" if model.fc.in_features == 2240 else "fft"
    return "raw"


@dataclass
class DiscoConfig:
    arch: str = "resnet"
    method: str = "raw"
    window_size: int = 1024
    hop_length: int = 1024
    scope: int = 1
    scale: bool = True
    outlier_filter: bool = False
    enrich: bool = True
    optimizer: str = "Adam"
    lr: float = 1e-4
    batch_size: int = 256
    n_epochs: int = 50
    early_stop_patience: int = 5
    early_stop_min_delta: float = 0.01
    split: Tuple[float, float, float] = (0.7, 0.2, 0.1)
    random_state: int = 28


def save_disco_checkpoint(path: str, model: nn.Module, cfg: DiscoConfig, extra: Optional[dict] = None) -> None:
    payload = {"kind": "disco", "arch": cfg.arch, "config": asdict(cfg), "model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_disco_checkpoint(path: str, device: str = "cpu") -> Tuple[nn.Module, DiscoConfig, dict]:
    """Load an EPG-Studio DiscoEPG checkpoint or a pickled reference model."""
    with _discoepg_aliases():
        obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, nn.Module):
        method = guess_method(obj)
        arch = {"resnet": "resnet"}.get(getattr(obj, "__arch__", "").lower(), getattr(obj, "__arch__", "cnn1d").lower())
        cfg = DiscoConfig(arch=arch, method=method)
        obj.eval()
        return obj.to(device), cfg, {"kind": "disco", "source": "DiscoEPG pickle"}
    cfg = DiscoConfig(**{k: v for k, v in obj.get("config", {}).items() if k in DiscoConfig.__dataclass_fields__})
    model = get_model(cfg.arch, cfg.method, window_size=cfg.window_size)
    model.load_state_dict(obj["model_state_dict"])
    model.eval()
    return model.to(device), cfg, obj


# ============================= Training (Segmentation.py) =============================

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float("inf")

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss - self.min_delta:
            self.min_validation_loss = float(validation_loss)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def _stratified_split(n_labels: np.ndarray, test_size: float, random_state: int):
    if test_size <= 0.0:
        return np.arange(len(n_labels), dtype=np.int64), np.zeros(0, dtype=np.int64)
    if test_size >= 1.0:
        return np.zeros(0, dtype=np.int64), np.arange(len(n_labels), dtype=np.int64)
    try:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(n_labels))
        a, b = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=n_labels)
        return a, b
    except ImportError:
        rng = np.random.default_rng(random_state)
        tr, te = [], []
        for c in np.unique(n_labels):
            ids = rng.permutation(np.flatnonzero(n_labels == c))
            k = int(round(len(ids) * test_size))
            te.extend(ids[:k]); tr.extend(ids[k:])
        return np.array(rng.permutation(tr), dtype=np.int64), np.array(rng.permutation(te), dtype=np.int64)


def train_validation_test_split(labels: np.ndarray, r=(0.7, 0.2, 0.1), random_state=28):
    if len(r) != 3:
        raise ValueError(f"split ratios must have 3 elements, got {r!r}")
    r_train, r_val, r_test = (float(x) for x in r)
    if r_train <= 0 or r_val < 0 or r_test < 0:
        raise ValueError(f"invalid split ratios {r!r}: train must be > 0 and val/test >= 0")
    total = r_train + r_val + r_test
    if total <= 0:
        raise ValueError(f"split ratios sum must be > 0, got {r!r}")
    test_frac = r_test / total
    val_frac = r_val / (r_train + r_val)
    idx_rest, idx_test = _stratified_split(labels, test_frac, random_state)
    sub_tr, sub_val = _stratified_split(labels[idx_rest], val_frac, random_state)
    return idx_rest[sub_tr], idx_rest[sub_val], idx_test


def scoring(true_label: np.ndarray, pred_label: np.ndarray) -> dict:
    """accuracy / macro F1 / precision / recall (sklearn semantics, zero_division=0)."""
    y, p = np.asarray(true_label), np.asarray(pred_label)
    if len(y) == 0:
        return {"accuracy": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    labels = np.unique(np.concatenate([y, p]))
    prec, rec, f1 = [], [], []
    for c in labels:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        re = tp / (tp + fn) if tp + fn else 0.0
        prec.append(pr); rec.append(re); f1.append(2 * pr * re / (pr + re) if pr + re else 0.0)
    return {"accuracy": round(float(np.mean(y == p)) * 100, 2), "f1": round(float(np.mean(f1)) * 100, 2),
            "precision": round(float(np.mean(prec)) * 100, 2), "recall": round(float(np.mean(rec)) * 100, 2)}


ProgressFn = Callable[[str, float], None]


def build_window_dataset(recordings: Sequence[Recording], cfg: DiscoConfig,
                         progress: Optional[ProgressFn] = None) -> Tuple[np.ndarray, np.ndarray]:
    d, l = [], []
    for i, rec in enumerate(recordings):
        ana = rec.load_ana()
        if ana is None:
            continue
        labels, times = ana_table(ana.points)
        if len(labels) < 2:
            continue
        x, y = generate_windows_train(rec.load_signal(), labels, times, cfg.window_size, cfg.hop_length,
                                      cfg.method, cfg.outlier_filter, cfg.scale, cfg.enrich,
                                      fs=float(getattr(rec, "fs", 100.0) or 100.0))
        if len(y):
            d.append(x); l.append(y)
        if progress:
            progress(f"Windowing {rec.name}", (i + 1) / max(1, len(recordings)))
    if not d:
        raise ValueError("No labelled windows could be generated from these recordings.")
    return np.concatenate(d), np.concatenate(l)


def train_disco(recordings: Sequence[Recording], cfg: DiscoConfig, progress: Optional[ProgressFn] = None,
                should_stop: Optional[Callable[[], bool]] = None,
                on_epoch: Optional[Callable[[dict], None]] = None,
                device: Optional[str] = None,
                on_batch: Optional[Callable[[float, float], None]] = None,
                init_state: Optional[dict] = None) -> Tuple[nn.Module, dict]:
    """EPGSegment.get_dataloaders + train + evaluate('test'), as in the reference.
    ``init_state`` (a state dict) starts from existing weights instead of the seeded init."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data, labels = build_window_dataset(recordings, cfg, progress)
    tr, va, te = train_validation_test_split(labels, cfg.split, cfg.random_state)

    model = get_model(cfg.arch, cfg.method, window_size=cfg.window_size).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    if cfg.optimizer == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=0.001)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.NLLLoss()
    X = torch.from_numpy(data)
    Y = torch.from_numpy(labels)

    def batches(idx, shuffle):
        order = np.random.permutation(idx) if shuffle else idx
        for s in range(0, len(order), cfg.batch_size):
            b = order[s:s + cfg.batch_size]
            yield model_input(model, X[b].to(device), cfg.method), Y[b].to(device)

    def evaluate(idx):
        model.eval()
        tot, preds = 0.0, []
        n_b = 0
        with torch.no_grad():
            for xb, yb in batches(idx, False):
                out = model(xb)
                tot += loss_fn(out, yb).item(); n_b += 1
                preds.append(out.argmax(-1).cpu().numpy())
        p = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
        return tot / max(1, n_b), p

    result = {"training_loss": [], "training_accuracy": [], "validation_loss": [], "validation_accuracy": [],
              "early_stopping_epoch": cfg.n_epochs, "n_windows": int(len(labels)),
              "class_counts": np.bincount(labels, minlength=7).tolist(),
              "split_sizes": [int(len(tr)), int(len(va)), int(len(te))]}
    stopper = EarlyStopper(cfg.early_stop_patience, cfg.early_stop_min_delta)
    early_state = None
    ema = None
    t0 = time.perf_counter()
    for epoch in range(cfg.n_epochs):
        if should_stop and should_stop():
            break
        model.train()
        tot, correct, n, n_b = 0.0, 0, 0, 0
        n_batches = max(1, int(np.ceil(len(tr) / cfg.batch_size)))
        for bi, (xb, yb) in enumerate(batches(tr, True)):
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n_b += 1
            ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
            correct += (out.detach().argmax(-1) == yb).sum().item(); n += len(yb)
            if on_batch and (bi % max(1, n_batches // 25) == 0 or bi == n_batches - 1):
                on_batch(epoch + (bi + 1) / n_batches, ema)
            if progress and (bi % 20 == 0):
                progress(f"Epoch {epoch + 1}/{cfg.n_epochs}", (epoch + bi / n_batches) / cfg.n_epochs)
        val_loss, vp = evaluate(va)
        val_acc = float(np.mean(vp == labels[va])) if len(va) else 0.0
        result["training_loss"].append(tot / max(1, n_b))
        result["training_accuracy"].append(correct / max(1, n))
        result["validation_loss"].append(val_loss)
        result["validation_accuracy"].append(val_acc)
        if early_state is None and stopper.early_stop(val_loss):
            result["early_stopping_epoch"] = epoch
            early_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if on_epoch:
            on_epoch({"epoch": epoch + 1, "train_loss": result["training_loss"][-1], "val_loss": val_loss,
                      "train_acc": result["training_accuracy"][-1], "val_acc": val_acc})
    _, tp = evaluate(te)
    result["test_score"] = scoring(labels[te], tp) if len(te) else {}
    result["training_time"] = time.perf_counter() - t0
    result["early_stopped_state"] = early_state
    return model, result


# ============================= Segmentation (EPGSegment.segment) =============================

def predict_windows(model: nn.Module, recording: np.ndarray, cfg: DiscoConfig,
                    device: Optional[str] = None, batch_size: int = 512) -> Tuple[np.ndarray, int]:
    device = device or next(model.parameters()).device
    hop = cfg.window_size // cfg.scope
    windows = generate_windows_test(recording, cfg.window_size, hop, cfg.method, cfg.outlier_filter, cfg.scale)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(windows), batch_size):
            xb = model_input(model, torch.from_numpy(windows[s:s + batch_size]).to(device), cfg.method)
            out.append(model(xb).cpu().numpy())
    log_proba = np.concatenate(out) if out else np.zeros((0, 7), dtype=np.float32)
    return log_proba, hop


def segment(model: nn.Module, recording: np.ndarray, cfg: DiscoConfig,
            device: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (encoded per-sample prediction, per-window log-probabilities)."""
    log_proba, hop = predict_windows(model, recording, cfg, device)
    if len(log_proba) == 0:
        return np.zeros(len(recording), dtype=np.int64), log_proba
    pred_windows = np.argmax(log_proba, axis=-1).ravel()
    pred = np.repeat(pred_windows, hop)
    if len(pred) > len(recording):
        pred = pred[:len(recording)]
    pred = np.concatenate([pred, np.repeat(pred[-1], len(recording) - len(pred))])
    return pred.astype(np.int64), log_proba


def overlap_rate(gt_points: Sequence[AnnotationPoint], pred_encoded: np.ndarray, fs: float = 100.0) -> float:
    labels, times = ana_table(gt_points)
    gt = dense_labels_from_ana(labels, times, fs=fs)
    n = min(len(gt), len(pred_encoded))
    if n == 0:
        return float("nan")
    return round(float(np.mean(gt[:n] == pred_encoded[:n])) * 100, 2)


def to_ana(pred_encoded: np.ndarray, voltage: Optional[np.ndarray] = None,
           t0: float = 0.0, fs: float = 100.0) -> List[AnnotationPoint]:
    """``to_ana``: transitions at i/fs s, last row = 99 at (n+1)/fs s."""
    lut = np.array(ana_labels, dtype=np.int64)
    seg = lut[np.clip(np.asarray(pred_encoded, dtype=np.int64), 0, 6)]
    pts: List[AnnotationPoint] = []
    if len(seg) == 0:
        return pts
    change = np.flatnonzero(np.diff(seg)) + 1
    starts = np.concatenate([[0], change])
    for s in starts:
        v = float(voltage[s]) if voltage is not None and s < len(voltage) else 0.0
        pts.append(AnnotationPoint(int(seg[s]), t0 + s / fs, v))
    pts.append(AnnotationPoint(99, t0 + (len(seg) + 1) / fs, 0.0))
    return pts


def train_disco_run(recordings: Sequence[Recording], cfg: DiscoConfig, out_dir: str, run_name: str = "disco",
                    progress: Optional[ProgressFn] = None, should_stop: Optional[Callable[[], bool]] = None,
                    on_epoch: Optional[Callable[[dict], None]] = None,
                    log: Optional[Callable[[str], None]] = None, device: Optional[str] = None,
                    on_batch: Optional[Callable[[float, float], None]] = None,
                    init_from: Optional[str] = None, meta: Optional[dict] = None) -> Tuple[str, dict]:
    """Train like ``EPGSegment.train`` and save an EPG-Studio run folder.

    ``init_from`` fine-tunes from an existing DiscoEPG checkpoint (EPG-Studio or a
    pickled reference model); its network and feature type are used.

    As in the reference, the final-epoch model is kept (``best_model.pt``); the
    model at the early-stopping epoch is saved alongside as ``early_stopped.pt``."""
    import json
    import os
    from datetime import datetime

    say = log or (lambda s: None)
    init_state = None
    if init_from:
        m0, c0, _ = load_disco_checkpoint(init_from, "cpu")
        cfg.arch, cfg.method = c0.arch, c0.method
        init_state = {k: v.detach().clone() for k, v in m0.state_dict().items()}
        say(f"Fine-tuning DiscoEPG {ARCH_LABELS.get(cfg.arch, cfg.arch)} ({cfg.method}) from {os.path.basename(init_from)}")
    model, result = train_disco(recordings, cfg, progress, should_stop, on_epoch, device, on_batch, init_state)
    if not result["training_loss"]:
        raise InterruptedError("Training stopped before the first epoch finished.")
    stamp = datetime.now().strftime("%y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_name) or "disco"
    run_dir = os.path.join(out_dir, f"{stamp}.disco_{cfg.arch}.{safe}.n={len(recordings)}")
    os.makedirs(run_dir, exist_ok=True)
    early = result.pop("early_stopped_state", None)
    save_disco_checkpoint(os.path.join(run_dir, "best_model.pt"), model, cfg, {"train_result": result})
    if early is not None:
        torch.save({"kind": "disco", "arch": cfg.arch, "config": asdict(cfg), "model_state_dict": early,
                    "epoch": result["early_stopping_epoch"]}, os.path.join(run_dir, "early_stopped.pt"))
    config = {"run_name": run_name, "created": stamp, "architecture": f"disco_{cfg.arch}", "disco": asdict(cfg),
              "recordings": [r.name for r in recordings], "test_score": result.get("test_score", {}),
              "n_windows": result["n_windows"], "split_sizes": result["split_sizes"],
              "early_stopping_epoch": result["early_stopping_epoch"], "initialized_from": init_from,
              "recording_files": [r.to_dict() for r in recordings],
              "data_dir": os.path.dirname(recordings[0].signal_paths[0]) if recordings else ""}
    config.update(meta or {})
    with open(os.path.join(run_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    say(f"DiscoEPG {ARCH_LABELS[cfg.arch]} trained on {result['n_windows']} windows; test windows: "
        f"accuracy {result['test_score'].get('accuracy')}%, macro F1 {result['test_score'].get('f1')}%")
    return os.path.join(run_dir, "best_model.pt"), {"run_dir": run_dir, **result}
