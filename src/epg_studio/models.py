import os
import math
from typing import Tuple, Optional, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Class Index Mapping:
# 0: NP (Code 1)
# 1: C  (Code 2)
# 2: pd (Code 8 / 3)
# 3: E1 (Code 4)
# 4: E2 (Code 5)
# 5: F  (Code 6)
# 6: G  (Code 7)

EPG_CANONICAL_ALLOWED = np.array([
    # To: NP, C, pd, E1, E2, F, G
    [1,  1,  0,  0,  0,  0,  0],  # From 0 (NP)
    [1,  1,  1,  1,  0,  1,  1],  # From 1 (C)
    [0,  1,  1,  0,  0,  0,  0],  # From 2 (pd)
    [1,  1,  0,  1,  1,  1,  0],  # From 3 (E1)
    [1,  1,  0,  1,  1,  0,  0],  # From 4 (E2)
    [1,  1,  0,  0,  0,  1,  0],  # From 5 (F)
    [1,  1,  0,  0,  0,  0,  1],  # From 6 (G)
], dtype=np.float32)

EPG_FORBIDDEN_MASK = 1.0 - EPG_CANONICAL_ALLOWED

# Class-specific self-transition persistence bonuses (per 0.1s Viterbi step)
# Sustained bouts (E2, G, F, E1, NP, C) strongly resist spurious switching;
# 'pd' (index 2) has a lower persistence bonus so it cleanly exits back to 'C' after 3-10 seconds.
CLASS_SELF_PERSISTENCE = np.array([
    14.0,  # 0: NP (sustained non-probing)
    10.0,  # 1: C  (pathway)
    4.5,   # 2: pd (brief 4-8s intracellular puncture)
    14.0,  # 3: E1 (phloem salivation)
    22.0,  # 4: E2 (multi-minute/hour phloem ingestion)
    18.0,  # 5: F  (sustained derailed stylet mechanics)
    20.0,  # 6: G  (sustained xylem ingestion)
], dtype=np.float32)


def compute_grammar_transition_loss(logits: torch.Tensor, grammar_weight: float = 0.25) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    p_t = probs[:, :, :-1]
    p_next = probs[:, :, 1:]

    leaving_i = F.relu(p_t - p_next)
    entering_j = F.relu(p_next - p_t)

    trans_change = torch.einsum("bil,bjl->bij", leaving_i, entering_j) / float(p_t.shape[-1])
    forbidden = torch.from_numpy(EPG_FORBIDDEN_MASK).to(logits.device)
    forbidden_penalty = torch.sum(trans_change * forbidden.unsqueeze(0), dim=(1, 2)).mean()

    smoothness_penalty = torch.mean(torch.abs(p_next - p_t))
    return grammar_weight * forbidden_penalty + 0.02 * smoothness_penalty


def viterbi_decode_epg(
    log_probs: np.ndarray,
    boundary_probs: Optional[np.ndarray] = None,
    fs: int = 100,
    step_samples: int = 10,
    persistence_scale: float = 1.0
) -> np.ndarray:
    """
    Duration-Prior & Boundary-Guided Canonical Viterbi Decoder.
    Uses class-specific persistence bonuses (`CLASS_SELF_PERSISTENCE`) and optional
    boundary change-point probabilities (`boundary_probs`) so sustained waveforms
    (E2, G, F, E1, NP) stay contiguous while 'pd' punctures remain sharp.
    """
    num_classes, n_samples = log_probs.shape
    if n_samples < step_samples:
        return np.argmax(log_probs, axis=0)

    n_blocks = n_samples // step_samples
    trimmed = log_probs[:, :n_blocks * step_samples]
    block_log_probs = trimmed.reshape(num_classes, n_blocks, step_samples).mean(axis=2).T  # (n_blocks, 7)

    if boundary_probs is not None and len(boundary_probs) >= n_blocks * step_samples:
        b_trim = boundary_probs[:n_blocks * step_samples]
        # Max-pool boundary probability within each 0.1s block
        block_bnd = b_trim.reshape(n_blocks, step_samples).max(axis=1)
    else:
        block_bnd = np.full(n_blocks, 0.25, dtype=np.float32)

    # Base transition matrix with -1e9 on forbidden biological transitions
    base_trans = np.full((num_classes, num_classes), -1e9, dtype=np.float32)
    allowed_indices = np.where(EPG_CANONICAL_ALLOWED > 0.5)
    base_trans[allowed_indices] = 0.0

    # Diagonal persistence bonus scaled by user setting
    diag_bonus = CLASS_SELF_PERSISTENCE * float(persistence_scale)

    dp = np.zeros((n_blocks, num_classes), dtype=np.float32)
    backpointers = np.zeros((n_blocks, num_classes), dtype=np.int32)

    init_bonus = np.array([0.5, 0.0, -5.0, -5.0, -5.0, -2.0, -2.0], dtype=np.float32)
    dp[0] = block_log_probs[0] + init_bonus

    for t in range(1, n_blocks):
        # When boundary_prob is high (near 1.0), reduce self-persistence penalty by up to 65%
        # so genuine transitions (like C -> pd -> C) switch crisply at the exact boundary
        bnd_factor = 1.0 - 0.65 * float(np.clip(block_bnd[t], 0.0, 1.0))
        step_trans = base_trans.copy()
        for c in range(num_classes):
            step_trans[c, c] = diag_bonus[c] * bnd_factor

        scores = dp[t - 1][:, None] + step_trans
        backpointers[t] = np.argmax(scores, axis=0)
        dp[t] = block_log_probs[t] + np.max(scores, axis=0)

    best_blocks = np.zeros(n_blocks, dtype=np.int64)
    best_blocks[-1] = int(np.argmax(dp[-1]))
    for t in range(n_blocks - 2, -1, -1):
        best_blocks[t] = backpointers[t + 1, best_blocks[t + 1]]

    dense_preds = np.repeat(best_blocks, step_samples)
    if len(dense_preds) < n_samples:
        dense_preds = np.pad(dense_preds, (0, n_samples - len(dense_preds)), mode="edge")
    return dense_preds


class EPGSpectralFilterbankStem(nn.Module):
    """
    8-Channel Bio-Acoustic & Voltage Envelope Filterbank Stem (mirrors human spectrogram + trace inspection):
      Ch 0: Clipped DC+AC potential (extracellular vs intracellular voltage level)
      Ch 1: 5.0s Macro baseline voltage
      Ch 2: Sharp puncture slope detector (highlights rapid pd membrane drops & recoveries)
      Ch 3: 1.0s Rolling RMS amplitude envelope (separates flat NP from active probing)
      Ch 4: Band 1 Power Envelope (1.0 - 3.5 Hz: slow C pathway waves)
      Ch 5: Band 2 Power Envelope (4.0 - 8.5 Hz: canonical E1, E2, G rhythmic carrier & pd subphases)
      Ch 6: Band 3 Power Envelope (8.5 - 13.0 Hz: waveform harmonics)
      Ch 7: Band 4 Power Envelope (13.0 - 22.0 Hz: fast sawtooth stylet mechanics 'F')
    """
    def __init__(self, fs: int = 100, kernel_size: int = 65):
        super().__init__()
        self.fs = fs
        self.pad = kernel_size // 2

        bands = [(1.0, 3.5), (4.0, 8.5), (8.5, 13.0), (13.0, 22.0)]
        t = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32) / float(fs)
        hann = 0.5 - 0.5 * torch.cos(2.0 * math.pi * torch.arange(kernel_size, dtype=torch.float32) / (kernel_size - 1))

        filters = []
        for f_low, f_high in bands:
            # Sinc bandpass filter windowed by Hann
            sinc_high = 2.0 * f_high * torch.sinc(2.0 * f_high * t)
            sinc_low = 2.0 * f_low * torch.sinc(2.0 * f_low * t)
            bp = (sinc_high - sinc_low) * hann
            bp = bp / (torch.norm(bp) + 1e-6)
            filters.append(bp)

        weight = torch.stack(filters, dim=0).unsqueeze(1)  # (4, 1, K)
        self.register_buffer("bp_weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        dc = torch.clamp(x, -8.0, 8.0)

        # 5-second macro baseline (or shorter if window < 501)
        k_macro = min(501, L if L % 2 == 1 else L - 1)
        if k_macro >= 11:
            macro_base = F.avg_pool1d(dc, kernel_size=k_macro, stride=1, padding=k_macro // 2)[:, :, :L]
        else:
            macro_base = dc.mean(dim=-1, keepdim=True).expand_as(dc)

        # 0.2s step slope for sharp intracellular punctures ('pd')
        step_k = min(20, max(1, L // 4))
        slope = F.pad(dc[:, :, step_k:] - dc[:, :, :-step_k], (step_k // 2, step_k - step_k // 2))[:, :, :L]

        # 1.0s RMS AC power envelope
        ac = dc - F.avg_pool1d(dc, kernel_size=min(101, k_macro), stride=1, padding=min(101, k_macro) // 2)[:, :, :L]
        rms_env = torch.sqrt(F.avg_pool1d(ac * ac, kernel_size=min(101, k_macro), stride=1, padding=min(101, k_macro) // 2)[:, :, :L] + 1e-5)

        # 4 Spectral Band Power Envelopes (log-compressed RMS of each frequency band)
        bp_out = F.conv1d(ac, self.bp_weight, padding=self.pad)[:, :, :L]  # (B, 4, L)
        bp_power = F.avg_pool1d(bp_out * bp_out, kernel_size=min(51, k_macro), stride=1, padding=min(51, k_macro) // 2)[:, :, :L]
        bp_env = torch.log1p(torch.sqrt(bp_power + 1e-6) * 5.0)

        return torch.cat([dc, macro_base, slope, rms_env, bp_env], dim=1)  # (B, 8, L)


class EPGFeatureStem1D(nn.Module):
    """4-Channel physiological stem for legacy/standard U-Net & CNN models."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dc = torch.clamp(x, -8.0, 8.0)
        if x.shape[-1] >= 101:
            trend = F.avg_pool1d(dc, kernel_size=101, stride=1, padding=50)[:, :, :dc.shape[-1]]
        else:
            trend = dc.mean(dim=-1, keepdim=True)
        ac = dc - trend
        if x.shape[-1] >= 51:
            env = torch.sqrt(F.avg_pool1d(ac * ac, kernel_size=51, stride=1, padding=25)[:, :, :dc.shape[-1]] + 1e-5)
        else:
            env = torch.abs(ac)
        diff = F.pad(dc[:, :, 1:] - dc[:, :, :-1], (1, 0)) * 4.0
        return torch.cat([dc, ac, env, diff], dim=1)


class ConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Dropout1d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(groups, out_ch),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class MultiScaleSpectralEPGNet(nn.Module):
    """
    Bio-Inspired Multi-Zoom Spectral & Boundary Dual-Head Segmenter ('spectral_zoom_net').
    Mirrors human EPG annotation:
      1. Decomposes the signal into 8 spectral bands & voltage envelopes (`EPGSpectralFilterbankStem`).
      2. Pools to 10 Hz (0.1s micro-step) to prevent 100 Hz sample noise memorization.
      3. Processes 3 parallel zoom scales:
         - Micro Zoom (0.1s resolution): detects sharp 'pd' punctures & transition edges.
         - Meso Zoom (1.0s resolution, multi-dilation TCN): captures 10-60s waveform patterns.
         - Macro Zoom (5.0s resolution, BiGRU + Self-Attention): captures multi-minute regimes (E2, G, F).
      4. Dual Heads: predicts both Waveform State Logits (7 classes) and Boundary Change-Point Logits (1 ch).
    """
    def __init__(
        self,
        num_classes: int = 7,
        base_ch: int = 32,
        tcn_blocks: int = 4,
        macro_dim: int = 64,
        dropout: float = 0.2
    ):
        super().__init__()
        self.base_ch = base_ch
        self.tcn_blocks = tcn_blocks
        self.macro_dim = macro_dim
        self.dropout = dropout

        self.spectral_stem = EPGSpectralFilterbankStem(fs=100, kernel_size=65)

        # Downsample from 100 Hz -> 10 Hz (0.1s micro resolution) using anti-aliased strided conv
        self.micro_stem = nn.Sequential(
            nn.Conv1d(8, base_ch, kernel_size=15, stride=10, padding=7),
            nn.GroupNorm(min(8, base_ch), base_ch),
            nn.GELU(),
            ConvBlock1D(base_ch, base_ch, kernel_size=5, dilation=1, dropout=dropout)
        )

        # Meso Zoom Stream (1.0s resolution: 10x pool from Micro) with dilated TCN stack
        meso_ch = base_ch * 2
        self.meso_down = nn.Sequential(
            nn.MaxPool1d(kernel_size=10, stride=10),
            ConvBlock1D(base_ch, meso_ch, kernel_size=5, dilation=1, dropout=dropout)
        )
        tcn_layers = []
        for b_i in range(max(1, tcn_blocks)):
            dil = 2 ** (b_i % 4)
            tcn_layers.append(ConvBlock1D(meso_ch, meso_ch, kernel_size=5, dilation=dil, dropout=dropout))
        self.meso_tcn = nn.Sequential(*tcn_layers)

        # Macro Zoom Stream (5.0s resolution: 5x pool from Meso) with BiGRU + Multihead Self-Attention
        self.macro_down = nn.Sequential(
            nn.AvgPool1d(kernel_size=5, stride=5),
            nn.Conv1d(meso_ch, macro_dim, kernel_size=3, padding=1),
            nn.GELU()
        )
        self.macro_gru = nn.GRU(
            input_size=macro_dim,
            hidden_size=macro_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0
        )
        self.macro_proj = nn.Linear(macro_dim * 2, macro_dim)

        # Multi-Zoom Fusion at 10 Hz (Micro + Upsampled Meso + Upsampled Macro)
        total_fused_ch = base_ch + meso_ch + macro_dim
        self.fusion_conv = nn.Sequential(
            nn.Dropout1d(dropout),
            ConvBlock1D(total_fused_ch, base_ch * 2, kernel_size=5, dilation=1, dropout=dropout),
            ConvBlock1D(base_ch * 2, base_ch, kernel_size=5, dilation=2, dropout=dropout)
        )

        # Head 1: 7-Class Waveform State Classifier
        self.state_head = nn.Conv1d(base_ch, num_classes, kernel_size=1)

        # Head 2: Transition Boundary Change-Point Detector (1 channel logit)
        self.boundary_head = nn.Sequential(
            nn.Conv1d(base_ch, base_ch // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(base_ch // 2, 1, kernel_size=1)
        )

    def forward_dual(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_len = x.shape[-1]
        spec_feat = self.spectral_stem(x)              # (B, 8, L_100Hz)
        micro_feat = self.micro_stem(spec_feat)        # (B, base_ch, L_10Hz)
        micro_len = micro_feat.shape[-1]

        # Meso stream (1 Hz)
        if micro_len >= 10:
            meso_in = self.meso_down(micro_feat)
            meso_feat = self.meso_tcn(meso_in)
            meso_up = F.interpolate(meso_feat, size=micro_len, mode="linear", align_corners=False)
        else:
            meso_feat = self.meso_tcn(
                F.interpolate(micro_feat, size=max(1, micro_len), mode="linear", align_corners=False).repeat(1, 2, 1)
            )
            meso_up = meso_feat

        # Macro stream (0.2 Hz / 5s chunks)
        if meso_feat.shape[-1] >= 5:
            macro_in = self.macro_down(meso_feat)      # (B, macro_dim, L_0.2Hz)
        else:
            macro_in = F.adaptive_avg_pool1d(meso_feat, 1)
            macro_in = self.macro_down[1:](macro_in)

        gru_out, _ = self.macro_gru(macro_in.permute(0, 2, 1))
        macro_ctx = self.macro_proj(gru_out).permute(0, 2, 1)
        macro_up = F.interpolate(macro_ctx, size=micro_len, mode="linear", align_corners=False)

        fused_10hz = self.fusion_conv(torch.cat([micro_feat, meso_up, macro_up], dim=1))

        state_10hz = self.state_head(fused_10hz)
        bnd_10hz = self.boundary_head(fused_10hz)

        state_logits = F.interpolate(state_10hz, size=orig_len, mode="linear", align_corners=False)
        bnd_logits = F.interpolate(bnd_10hz, size=orig_len, mode="linear", align_corners=False).squeeze(1)
        return state_logits, bnd_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state_logits, _ = self.forward_dual(x)
        return state_logits


class DiscoCNN1D(nn.Module):
    """Baseline sliding-window 1D-CNN modeled after DiscoEPG."""
    def __init__(self, num_classes: int = 7, base_ch: int = 64, dropout: float = 0.1, in_channels: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.stem = EPGFeatureStem1D() if in_channels == 4 else nn.Identity()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, base_ch, kernel_size=9, stride=2, padding=12, dilation=3),
            nn.BatchNorm1d(base_ch),
            nn.ReLU(inplace=True),
            nn.Dropout1d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv1d(base_ch, base_ch * 2, kernel_size=9, stride=2, padding=12, dilation=3),
            nn.BatchNorm1d(base_ch * 2),
            nn.ReLU(inplace=True),
            nn.Dropout1d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv1d(base_ch * 2, base_ch, kernel_size=9, stride=2, padding=12, dilation=3),
            nn.BatchNorm1d(base_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(base_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1 and self.in_channels == 4:
            x = self.stem(x)
        feat = self.features(x).squeeze(-1)
        return self.classifier(feat)


class EPGUNet1D(nn.Module):
    """Dense sample-to-sample 1D U-Net with spatial skip-connection dropout to prevent Epoch 1 memorization."""
    def __init__(self, num_classes: int = 7, base_ch: int = 32, dropout: float = 0.15, in_channels: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.stem = EPGFeatureStem1D() if in_channels == 4 else nn.Identity()

        self.enc1 = ConvBlock1D(in_channels, base_ch, kernel_size=7, dropout=dropout)
        self.enc2 = ConvBlock1D(base_ch, base_ch * 2, kernel_size=7, dropout=dropout)
        self.enc3 = ConvBlock1D(base_ch * 2, base_ch * 4, kernel_size=5, dilation=2, dropout=dropout)
        self.enc4 = ConvBlock1D(base_ch * 4, base_ch * 8, kernel_size=5, dilation=4, dropout=dropout)

        self.pool = nn.MaxPool1d(4, stride=4)
        self.skip_drop = nn.Dropout1d(min(0.4, dropout + 0.1))
        self.bottleneck = ConvBlock1D(base_ch * 8, base_ch * 8, kernel_size=5, dilation=8, dropout=dropout)

        self.dec4 = ConvBlock1D(base_ch * 16, base_ch * 4, dropout=dropout)
        self.dec3 = ConvBlock1D(base_ch * 8, base_ch * 2, dropout=dropout)
        self.dec2 = ConvBlock1D(base_ch * 4, base_ch, dropout=dropout)
        self.dec1 = ConvBlock1D(base_ch * 2, base_ch, dropout=dropout)

        self.head = nn.Conv1d(base_ch, num_classes, kernel_size=1)

    def _upsample_concat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return torch.cat([x, self.skip_drop(skip)], dim=1)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[1] == 1 and self.in_channels == 4:
            x = self.stem(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(self._upsample_concat(b, e4))
        d3 = self.dec3(self._upsample_concat(d4, e3))
        d2 = self.dec2(self._upsample_concat(d3, e2))
        d1 = self.dec1(self._upsample_concat(d2, e1))
        return d1, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1, _ = self.forward_features(x)
        return self.head(d1)


class ContextEPGNet(nn.Module):
    """Hybrid 1D U-Net + Relative Positional Transformer Context Model."""
    def __init__(
        self,
        num_classes: int = 7,
        base_ch: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
        in_channels: int = 4
    ):
        super().__init__()
        self.unet = EPGUNet1D(num_classes=num_classes, base_ch=base_ch, dropout=dropout, in_channels=in_channels)
        d_model = base_ch * 8
        if d_model % nhead != 0:
            nhead = 4 if d_model % 4 == 0 else 2

        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.pos_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.context_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.context_proj = nn.Conv1d(d_model, base_ch, kernel_size=1)
        self.fusion_head = nn.Sequential(
            ConvBlock1D(base_ch * 2, base_ch, kernel_size=5, dropout=dropout),
            nn.Conv1d(base_ch, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_feat, bottleneck = self.unet.forward_features(x)
        b_pos = bottleneck + self.pos_conv(bottleneck)
        tokens = self.pos_norm(b_pos.permute(0, 2, 1))
        ctx_tokens = self.context_transformer(tokens).permute(0, 2, 1)

        ctx_up = F.interpolate(
            self.context_proj(ctx_tokens), size=local_feat.shape[-1], mode="linear", align_corners=False
        )
        fused = torch.cat([local_feat, ctx_up], dim=1)
        return self.fusion_head(fused)


def build_model(
    arch: str,
    num_classes: int = 7,
    base_ch: int = 32,
    nhead: int = 4,
    num_layers: int = 2,
    tcn_blocks: int = 4,
    macro_dim: int = 64,
    dropout: float = 0.15,
    in_channels: int = 4
) -> nn.Module:
    if arch == "spectral_zoom_net":
        return MultiScaleSpectralEPGNet(
            num_classes=num_classes,
            base_ch=base_ch,
            tcn_blocks=tcn_blocks,
            macro_dim=macro_dim,
            dropout=dropout
        )
    elif arch == "disco_cnn":
        return DiscoCNN1D(num_classes=num_classes, base_ch=base_ch, dropout=dropout, in_channels=in_channels)
    elif arch == "unet1d":
        return EPGUNet1D(num_classes=num_classes, base_ch=base_ch, dropout=dropout, in_channels=in_channels)
    else:
        return ContextEPGNet(
            num_classes=num_classes,
            base_ch=base_ch,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            in_channels=in_channels
        )


def _infer_hparams_from_state_dict(sd: Dict[str, torch.Tensor], fallback_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Inspects saved weight tensors to reconstruct exact model hyperparameters automatically.
    """
    if "micro_stem.0.weight" in sd:
        arch = "spectral_zoom_net"
        base_ch = int(sd["micro_stem.0.weight"].shape[0])
        in_channels = 8
        tcn_ids = {
            int(k.split(".")[1]) for k in sd.keys()
            if k.startswith("meso_tcn.") and k.split(".")[1].isdigit()
        }
        tcn_blocks = (max(tcn_ids) + 1) if tcn_ids else int(fallback_cfg.get("tcn_blocks", 4))
        macro_dim = int(sd["macro_proj.weight"].shape[0]) if "macro_proj.weight" in sd else int(fallback_cfg.get("macro_dim", 64))
        num_layers = 2
    elif "unet.enc1.conv.0.weight" in sd:
        arch = "context_unet"
        w = sd["unet.enc1.conv.0.weight"]
        base_ch = int(w.shape[0])
        in_channels = int(w.shape[1])
        layer_ids = {
            int(k.split(".")[2]) for k in sd.keys()
            if k.startswith("context_transformer.layers.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
        }
        num_layers = (max(layer_ids) + 1) if layer_ids else int(fallback_cfg.get("transformer_layers", 2))
        tcn_blocks = 4
        macro_dim = 64
    elif "enc1.conv.0.weight" in sd:
        arch = "unet1d"
        w = sd["enc1.conv.0.weight"]
        base_ch = int(w.shape[0])
        in_channels = int(w.shape[1])
        num_layers = 2
        tcn_blocks = 4
        macro_dim = 64
    elif "features.0.weight" in sd:
        arch = "disco_cnn"
        w = sd["features.0.weight"]
        base_ch = int(w.shape[0])
        in_channels = int(w.shape[1])
        num_layers = 1
        tcn_blocks = 4
        macro_dim = 64
    else:
        arch = fallback_cfg.get("architecture", "spectral_zoom_net")
        base_ch = int(fallback_cfg.get("base_channels", 32))
        in_channels = int(fallback_cfg.get("in_channels", 4))
        num_layers = int(fallback_cfg.get("transformer_layers", 2))
        tcn_blocks = int(fallback_cfg.get("tcn_blocks", 4))
        macro_dim = int(fallback_cfg.get("macro_dim", 64))

    return {
        "arch": arch,
        "base_ch": base_ch,
        "in_channels": in_channels,
        "num_layers": num_layers,
        "tcn_blocks": tcn_blocks,
        "macro_dim": macro_dim,
        "nhead": int(fallback_cfg.get("transformer_heads", 4)),
        "dropout": float(fallback_cfg.get("dropout", 0.15)),
    }


def load_trained_checkpoint(ckpt_path: str, device: Optional[str] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    sd = payload["model_state_dict"]

    hp = _infer_hparams_from_state_dict(sd, cfg)
    model = build_model(
        arch=hp["arch"],
        num_classes=7,
        base_ch=hp["base_ch"],
        nhead=hp["nhead"],
        num_layers=hp["num_layers"],
        tcn_blocks=hp["tcn_blocks"],
        macro_dim=hp["macro_dim"],
        dropout=hp["dropout"],
        in_channels=hp["in_channels"]
    )

    model_sd = model.state_dict()
    compatible_sd = {
        k: v for k, v in sd.items()
        if k in model_sd and model_sd[k].shape == v.shape
    }
    model.load_state_dict(compatible_sd, strict=False)
    model.to(device)
    model.eval()

    payload["resolved_hparams"] = hp
    return model, payload


def robust_normalize_signal(voltage: np.ndarray) -> np.ndarray:
    v = np.asarray(voltage, dtype=np.float32)
    med = np.median(v)
    q75, q25 = np.percentile(v, [75, 25])
    iqr = float(q75 - q25)
    scale = iqr if iqr > 1e-3 else (float(np.std(v)) + 1e-5)
    return ((v - med) / scale).astype(np.float32)


def run_sliding_inference(
    model: nn.Module,
    voltage: np.ndarray,
    arch: str = "spectral_zoom_net",
    fs: int = 100,
    window_samples: int = 12000,
    use_viterbi_grammar: bool = True,
    persistence_scale: float = 1.0,
    device: Optional[str] = None
) -> np.ndarray:
    """
    Runs 50%-overlapping sliding window inference with raised-cosine blending
    (eliminating chunk-boundary discontinuities) followed by Boundary-Guided
    Duration-Prior Viterbi Decoding.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)
    v_norm = robust_normalize_signal(voltage)
    n_samples = len(v_norm)
    full_log_probs = np.zeros((7, n_samples), dtype=np.float32)
    weight_acc = np.zeros(n_samples, dtype=np.float32)
    full_bnd_probs = np.zeros(n_samples, dtype=np.float32)
    has_dual_head = hasattr(model, "forward_dual")

    with torch.no_grad():
        if arch == "disco_cnn":
            win_size = 1024
            for start in range(0, n_samples, win_size):
                chunk = v_norm[start:start + win_size]
                if len(chunk) < win_size:
                    chunk = np.pad(chunk, (0, win_size - len(chunk)))
                tensor_in = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(0).to(device)
                logits = model(tensor_in)
                lp = F.log_softmax(logits, dim=-1).squeeze(0).cpu().numpy()[:, None]
                end_idx = min(n_samples, start + win_size)
                full_log_probs[:, start:end_idx] = lp
        else:
            chunk_size = max(2048, window_samples)
            stride = max(1024, chunk_size // 2)
            # Raised-cosine blending window so overlapping chunks merge seamlessly
            blend_win = np.hanning(chunk_size).astype(np.float32) + 0.05

            for start in range(0, n_samples, stride):
                end = min(n_samples, start + chunk_size)
                actual_len = end - start
                chunk = v_norm[start:end]
                if actual_len < chunk_size:
                    chunk = np.pad(chunk, (0, chunk_size - actual_len))

                tensor_in = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(0).to(device)
                if has_dual_head:
                    s_logits, b_logits = model.forward_dual(tensor_in)
                    lp = F.log_softmax(s_logits.squeeze(0), dim=0).cpu().numpy()[:, :actual_len]
                    bp = torch.sigmoid(b_logits.squeeze(0)).cpu().numpy()[:actual_len]
                else:
                    s_logits = model(tensor_in)
                    lp = F.log_softmax(s_logits.squeeze(0), dim=0).cpu().numpy()[:, :actual_len]
                    bp = None

                w = blend_win[:actual_len]
                full_log_probs[:, start:end] += lp * w[None, :]
                if bp is not None:
                    full_bnd_probs[start:end] += bp * w
                weight_acc[start:end] += w

                if end == n_samples:
                    break

            valid_w = np.maximum(weight_acc, 1e-6)
            full_log_probs /= valid_w[None, :]
            if has_dual_head:
                full_bnd_probs /= valid_w

    if use_viterbi_grammar:
        return viterbi_decode_epg(
            full_log_probs,
            boundary_probs=full_bnd_probs if has_dual_head else None,
            fs=fs,
            persistence_scale=persistence_scale
        )
    return np.argmax(full_log_probs, axis=0)