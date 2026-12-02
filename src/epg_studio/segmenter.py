"""
EPG context segmenter: frame-level waveform recognition with long temporal context.

Pipeline (100 Hz input, 4 Hz output frames = 0.25 s):

1. Frame encoder, three complementary views of each 0.25 s frame:
     * log power spectrum (2.56 s Hann STFT, 0.4-25 Hz),
     * voltage level / spread / range / roughness statistics,
     * a small learned convolution over the raw trace (waveform shape).
2. Local context: residual dilated convolutions (receptive field about +/-15 s).
3. Long context: bidirectional GRU over 2 s tokens spanning the whole input chunk
   (30 min at inference), upsampled and fused back into the frame features.
4. Per-frame class posteriors (NP, C, E1, E2, F, G, pd), decoded by the
   grammar/duration HMM in ``decoding.py``.

Signals are normalised per recording (median and 0.5-99.5 % range), so absolute
voltage level, which separates intra- from extracellular waveforms, is kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .epg_io import NUM_CLASSES

FS = 100
FRAME_HOP = 25            # samples per output frame (0.25 s)
FRAME_SEC = FRAME_HOP / FS
N_FFT = 256
MAX_BIN = 65              # bins 1..64 -> 0.39..25 Hz
FINE_N_FFT = 64
FINE_MAX_BIN = 33         # bins 1..32 -> 1.56..50 Hz


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2):
        if ch % g == 0:
            return g
    return 1


def normalize_recording(v: np.ndarray) -> Tuple[np.ndarray, float, float]:
    v = np.asarray(v, dtype=np.float32)
    if len(v) == 0:
        return v, 0.0, 1.0
    sample = v[:: max(1, len(v) // 400000)]
    center = float(np.median(sample))
    lo, hi = np.percentile(sample, [0.5, 99.5])
    scale = float(max(hi - lo, 1e-3))
    return np.clip((v - center) / scale, -8.0, 8.0).astype(np.float32), center, scale


@dataclass
class SegmenterConfig:
    width: int = 96
    local_blocks: int = 5
    context_hidden: int = 64
    context_pool: int = 8      # frames per context token (8 x 0.25 s = 2 s)
    dropout: float = 0.20
    fine_n_fft: int = FINE_N_FFT


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=2 * dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(_gn_groups(ch), ch)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.norm2 = nn.GroupNorm(_gn_groups(ch), ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(self.drop(h)))
        return F.gelu(x + h)


class FrameEncoder(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.spec_proj = nn.Sequential(nn.Conv1d(MAX_BIN - 1, width, 1), nn.GELU())
        self.stat_proj = nn.Sequential(nn.Conv1d(5, width // 4, 1), nn.GELU())
        self.wave = nn.Sequential(
            nn.Conv1d(1, 16, 11, padding=5), nn.GELU(),
            nn.Conv1d(16, 32, 5, stride=5), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv1d(32, width // 2, 5, stride=5), nn.GELU(),
        )
        self.fuse = nn.Sequential(nn.Conv1d(width + width // 4 + width // 2, width, 1),
                                  nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) normalised signal, L multiple of FRAME_HOP
        B, L = x.shape
        T = L // FRAME_HOP
        if T == 0:
            return torch.zeros((B, self.fuse[0].out_channels, 0), device=x.device, dtype=x.dtype)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            if L < N_FFT:
                xf_stft = F.pad(xf, (0, N_FFT - L), mode="replicate")
            else:
                xf_stft = xf
            spec = torch.stft(xf_stft, N_FFT, hop_length=FRAME_HOP, window=self.window.float(), center=True,
                              pad_mode="reflect", return_complex=True)
            power = spec[:, 1:MAX_BIN, :T].abs().pow(2)
            spec_feat = torch.log1p(power * 100.0)
            frames = xf[:, : T * FRAME_HOP].reshape(B, T, FRAME_HOP)
            stats = torch.stack([
                frames.mean(-1), frames.std(-1), frames.amax(-1) - frames.amin(-1),
                (frames[..., 1:] - frames[..., :-1]).abs().mean(-1) * 10.0,
                frames.amin(-1),
            ], dim=1)
        spec_out = self.spec_proj(spec_feat.to(x.dtype))
        stat_out = self.stat_proj(stats.to(x.dtype))
        wave = self.wave(x[:, None, : T * FRAME_HOP])[..., :T]
        return self.fuse(torch.cat([spec_out, stat_out, wave], dim=1))


class FineBoundaryBranch(nn.Module):
    """Lightweight dropout-regularized pd/boundary residual branch.

    Extracts fine-temporal STFT power (``FINE_N_FFT=64``) and short-window DC
    step-contrast features ``[delta_back, delta_fwd, dev_ma10]``.
    """

    def __init__(self, width: int, dropout: float, fine_n_fft: int = FINE_N_FFT):
        super().__init__()
        self.fine_n_fft = int(fine_n_fft)
        self.fine_max_bin = self.fine_n_fft // 2 + 1
        self.register_buffer("fine_window", torch.hann_window(self.fine_n_fft), persistent=False)

        w_fine = max(8, width // 4)
        w_stat = max(8, width // 4)
        w_mid = max(16, width // 2)
        self.fine_proj = nn.Sequential(nn.Conv1d(self.fine_max_bin - 1, w_fine, 1), nn.GELU())
        self.contrast_proj = nn.Sequential(nn.Conv1d(3, w_stat, 1), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Conv1d(w_fine + w_stat, w_mid, 1),
            nn.GroupNorm(_gn_groups(w_mid), w_mid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = ResBlock(w_mid, 1, dropout)
        self.out_proj = nn.Conv1d(w_mid, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        T = L // FRAME_HOP
        if T == 0:
            return torch.zeros((B, self.out_proj.out_channels, 0), device=x.device, dtype=x.dtype)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            xf_fine = F.pad(xf, (0, self.fine_n_fft - L), mode="replicate") if L < self.fine_n_fft else xf
            spec_f = torch.stft(
                xf_fine,
                self.fine_n_fft,
                hop_length=FRAME_HOP,
                window=self.fine_window.float(),
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            pow_f = spec_f[:, 1:self.fine_max_bin, :T].abs().pow(2)
            feat_f = torch.log1p(pow_f * 100.0)

            frames = xf[:, : T * FRAME_HOP].reshape(B, T, FRAME_HOP)
            f_mean = frames.mean(-1)
            mean_pad4 = F.pad(f_mean.unsqueeze(1), (4, 4), mode="replicate").squeeze(1)
            delta_back = f_mean - mean_pad4[:, :-8]
            delta_fwd = mean_pad4[:, 8:] - f_mean
            ma10 = F.avg_pool1d(
                F.pad(f_mean.unsqueeze(1), (20, 20), mode="replicate"),
                kernel_size=41,
                stride=1,
            ).squeeze(1)
            dev_ma10 = f_mean - ma10
            contrast = torch.stack([delta_back, delta_fwd, dev_ma10], dim=1)

        fine_out = self.fine_proj(feat_f.to(x.dtype))
        stat_out = self.contrast_proj(contrast.to(x.dtype))
        return self.out_proj(self.res(self.fuse(torch.cat([fine_out, stat_out], dim=1))))


class EPGContextSegmenter(nn.Module):
    """Context segmenter with multi-scale frame encoder, BiGRU long context,
    and a zero-initialized fine-temporal pd/boundary residual branch."""

    def __init__(self, cfg: Optional[SegmenterConfig] = None):
        super().__init__()
        self.cfg = cfg or SegmenterConfig()
        c = self.cfg
        self.encoder = FrameEncoder(c.width, c.dropout)
        self.local = nn.Sequential(*[ResBlock(c.width, 2 ** (i % 5), c.dropout) for i in range(c.local_blocks)])
        self.context_in = nn.Conv1d(c.width, c.context_hidden, 1)
        self.context_rnn = nn.GRU(
            c.context_hidden, c.context_hidden, num_layers=2, batch_first=True,
            bidirectional=True, dropout=c.dropout,
        )
        self.context_out = nn.Conv1d(2 * c.context_hidden, c.width, 1)
        self.fine_branch = FineBoundaryBranch(c.width, c.dropout, fine_n_fft=c.fine_n_fft)
        self.alpha = nn.Parameter(torch.zeros(1, c.width, 1))
        self.fuse = nn.Sequential(ResBlock(c.width, 1, c.dropout), ResBlock(c.width, 2, c.dropout))
        self.head = nn.Conv1d(c.width, NUM_CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L) normalised 100 Hz signal -> (B, K, L // 25) logits."""
        h = self.local(self.encoder(x))
        T = h.shape[-1]
        if T == 0:
            return torch.zeros((x.shape[0], NUM_CLASSES, 0), device=x.device, dtype=x.dtype)
        p = self.cfg.context_pool
        pad = (-T) % p
        hp = F.pad(h, (0, pad), mode="replicate") if pad else h
        tok = F.avg_pool1d(self.context_in(hp), p)
        ctx, _ = self.context_rnn(tok.transpose(1, 2))
        ctx = self.context_out(ctx.transpose(1, 2))
        ctx = F.interpolate(ctx, size=T + pad, mode="linear", align_corners=False)[..., :T]
        fine_feat = self.fine_branch(x)
        gate = 0.25 * torch.tanh(self.alpha)
        return self.head(self.fuse(h + ctx + gate * fine_feat))


def build_segmenter(hparams: Optional[dict] = None) -> EPGContextSegmenter:
    hp = dict(hparams or {})
    if hp.get("model_kind") == "v1":
        raise ValueError("Legacy v1 context segmenter models are no longer supported.")
    cfg = SegmenterConfig(**{k: v for k, v in hp.items() if k in SegmenterConfig.__dataclass_fields__})
    return EPGContextSegmenter(cfg)


def _overlap_ramp(length: int, ov_left: int, ov_right: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if ov_left > 0:
        n = min(ov_left, length)
        w[:n] *= 0.5 * (1.0 - np.cos(np.pi * (np.arange(n, dtype=np.float32) + 0.5) / n))
    if ov_right > 0:
        n = min(ov_right, length)
        w[-n:] *= 0.5 * (1.0 + np.cos(np.pi * (np.arange(n, dtype=np.float32) + 0.5) / n))
    return w


@torch.no_grad()
def predict_log_posteriors(
    model: nn.Module,
    voltage: np.ndarray,
    device: Optional[str] = None,
    chunk_sec: float = 1800.0,
    context_sec: float = 120.0,
    progress: Optional[Callable[[float], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    normalize: bool = True,
    overlap_sec: float = 0.0,
    batch_size: int = 2,
    use_amp: bool = True,
) -> np.ndarray:
    """Frame log posteriors (T x K) for a full recording, processed in overlapping
    chunks blended smoothly in probability space across chunk boundaries."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    v = normalize_recording(voltage)[0] if normalize else np.asarray(voltage, dtype=np.float32)
    T = len(v) // FRAME_HOP
    if T == 0:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)

    core = max(1, int(round(chunk_sec / FRAME_SEC)))
    ctx = max(0, int(round(context_sec / FRAME_SEC)))
    overlap = max(0, min(core // 2, int(round(overlap_sec / FRAME_SEC))))
    amp_on = bool(use_amp and dev.type == "cuda")
    min_len = 64 * FRAME_HOP

    if T <= core:
        windows = [(0, T)]
    else:
        step = max(1, core - overlap)
        windows = []
        w0 = 0
        while w0 < T:
            w1 = min(T, w0 + core)
            windows.append((w0, w1))
            if w1 >= T:
                break
            w0 += step

    if len(windows) == 1:
        if should_stop and should_stop():
            raise InterruptedError("Inference cancelled")
        w0, w1 = windows[0]
        a0, a1 = max(0, w0 - ctx), min(T, w1 + ctx)
        seg = v[a0 * FRAME_HOP: a1 * FRAME_HOP]
        pad = max(0, min_len - len(seg))
        arr = np.pad(seg, (0, pad), mode="edge") if pad else seg
        x = torch.from_numpy(np.ascontiguousarray(arr)).float()[None].to(dev)
        with torch.amp.autocast("cuda", enabled=amp_on):
            logits = model(x)
        lp = F.log_softmax(logits.float(), dim=1)[0].T.cpu().numpy()
        out = lp[w0 - a0: w1 - a0].astype(np.float32, copy=False)
        if progress:
            progress(1.0)
        return out

    prob_acc = np.zeros((T, NUM_CLASSES), dtype=np.float64)
    weight_acc = np.zeros(T, dtype=np.float64)

    # Group consecutive chunks sharing identical padded length into mini-batches
    items = []
    for i, (w0, w1) in enumerate(windows):
        a0, a1 = max(0, w0 - ctx), min(T, w1 + ctx)
        seg_len = max(min_len, (a1 - a0) * FRAME_HOP)
        ov_l = overlap if i > 0 else 0
        ov_r = overlap if i < len(windows) - 1 else 0
        items.append((i, w0, w1, a0, a1, seg_len, ov_l, ov_r))

    bs = max(1, int(batch_size))
    idx = 0
    done = 0
    while idx < len(items):
        if should_stop and should_stop():
            raise InterruptedError("Inference cancelled")
        target_len = items[idx][5]
        batch = []
        while idx < len(items) and len(batch) < bs and items[idx][5] == target_len:
            batch.append(items[idx])
            idx += 1

        xs = []
        for _, _, _, a0, a1, _, _, _ in batch:
            seg = v[a0 * FRAME_HOP: a1 * FRAME_HOP]
            pad = max(0, min_len - len(seg))
            xs.append(np.pad(seg, (0, pad), mode="edge") if pad else seg)
        xb = torch.from_numpy(np.ascontiguousarray(np.stack(xs))).float().to(dev)
        with torch.amp.autocast("cuda", enabled=amp_on):
            logits = model(xb)
        lp_batch = F.log_softmax(logits.float(), dim=1).transpose(1, 2).cpu().numpy()

        for b_i, (_, w0, w1, a0, _, _, ov_l, ov_r) in enumerate(batch):
            core_lp = lp_batch[b_i, w0 - a0: w1 - a0]
            w = _overlap_ramp(w1 - w0, ov_l, ov_r)
            prob_acc[w0:w1] += w[:, None] * np.exp(core_lp.astype(np.float64))
            weight_acc[w0:w1] += w

        done += len(batch)
        if progress:
            progress(done / len(items))

    prob_acc /= np.maximum(weight_acc[:, None], 1e-12)
    return np.log(np.maximum(prob_acc, 1e-12)).astype(np.float32)
