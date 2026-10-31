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
from dataclasses import asdict, dataclass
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
    width: int = 64
    local_blocks: int = 5
    context_hidden: int = 64
    context_pool: int = 8      # frames per context token (8 x 0.25 s = 2 s)
    dropout: float = 0.15


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=2 * dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.norm2 = nn.GroupNorm(8, ch)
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
        spec = torch.stft(x, N_FFT, hop_length=FRAME_HOP, window=self.window, center=True,
                          pad_mode="reflect", return_complex=True)
        power = spec[:, 1:MAX_BIN, :T].abs().pow(2)
        spec_feat = torch.log1p(power * 100.0)
        frames = x[:, : T * FRAME_HOP].reshape(B, T, FRAME_HOP)
        stats = torch.stack([
            frames.mean(-1), frames.std(-1), frames.amax(-1) - frames.amin(-1),
            (frames[..., 1:] - frames[..., :-1]).abs().mean(-1) * 10.0,
            frames.amin(-1),
        ], dim=1)
        wave = self.wave(x[:, None, : T * FRAME_HOP])[..., :T]
        return self.fuse(torch.cat([self.spec_proj(spec_feat), self.stat_proj(stats), wave], dim=1))


class EPGContextSegmenter(nn.Module):
    def __init__(self, cfg: Optional[SegmenterConfig] = None):
        super().__init__()
        self.cfg = cfg or SegmenterConfig()
        c = self.cfg
        self.encoder = FrameEncoder(c.width, c.dropout)
        self.local = nn.Sequential(*[ResBlock(c.width, 2 ** (i % 5), c.dropout) for i in range(c.local_blocks)])
        self.context_in = nn.Conv1d(c.width, c.context_hidden, 1)
        self.context_rnn = nn.GRU(c.context_hidden, c.context_hidden, num_layers=2, batch_first=True,
                                  bidirectional=True, dropout=c.dropout)
        self.context_out = nn.Conv1d(2 * c.context_hidden, c.width, 1)
        self.fuse = nn.Sequential(ResBlock(c.width, 1, c.dropout), ResBlock(c.width, 2, c.dropout))
        self.head = nn.Conv1d(c.width, NUM_CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L) normalised 100 Hz signal -> (B, K, L // 25) logits."""
        h = self.local(self.encoder(x))
        T = h.shape[-1]
        p = self.cfg.context_pool
        pad = (-T) % p
        hp = F.pad(h, (0, pad), mode="replicate") if pad else h
        tok = F.avg_pool1d(self.context_in(hp), p)                       # (B, C, T/p)
        ctx, _ = self.context_rnn(tok.transpose(1, 2))
        ctx = self.context_out(ctx.transpose(1, 2))
        ctx = F.interpolate(ctx, size=T + pad, mode="linear", align_corners=False)[..., :T]
        return self.head(self.fuse(h + ctx))


def build_segmenter(hparams: Optional[dict] = None) -> EPGContextSegmenter:
    cfg = SegmenterConfig(**{k: v for k, v in (hparams or {}).items() if k in SegmenterConfig.__dataclass_fields__})
    return EPGContextSegmenter(cfg)


@torch.no_grad()
def predict_log_posteriors(model: EPGContextSegmenter, voltage: np.ndarray, device: Optional[str] = None,
                           chunk_sec: float = 1800.0, context_sec: float = 120.0,
                           progress: Optional[Callable[[float], None]] = None,
                           should_stop: Optional[Callable[[], bool]] = None,
                           normalize: bool = True) -> np.ndarray:
    """Frame log posteriors (T x K) for a full recording, processed in overlapping
    chunks whose edges are discarded."""
    device = device or next(model.parameters()).device
    model.eval()
    v = normalize_recording(voltage)[0] if normalize else np.asarray(voltage, dtype=np.float32)
    T = len(v) // FRAME_HOP
    out = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    if T == 0:
        return out
    core = int(chunk_sec / FRAME_SEC)
    ctx = int(context_sec / FRAME_SEC)
    n_chunks = max(1, math.ceil(T / core))
    for i in range(n_chunks):
        if should_stop and should_stop():
            raise InterruptedError("Inference cancelled")
        c0, c1 = i * core, min(T, (i + 1) * core)
        a0, a1 = max(0, c0 - ctx), min(T, c1 + ctx)
        seg = v[a0 * FRAME_HOP: a1 * FRAME_HOP]
        # pad very short inputs so the STFT and pooling are well defined
        min_len = 64 * FRAME_HOP
        pad = max(0, min_len - len(seg))
        x = torch.from_numpy(np.pad(seg, (0, pad), mode="edge") if pad else seg).float()[None].to(device)
        lp = F.log_softmax(model(x), dim=1)[0].T.cpu().numpy()
        out[c0:c1] = lp[c0 - a0: c1 - a0]
        if progress:
            progress((i + 1) / n_chunks)
    return out
