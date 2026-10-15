import os
from typing import Tuple, Optional, Dict, Any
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

# Canonical EPG Allowed Transition Matrix: ALLOWED[from_cls, to_cls] = 1 (allowed) or 0 (forbidden)
EPG_CANONICAL_ALLOWED = np.array([
    # To: NP, C, pd, E1, E2, F, G
    [1,  1,  0,  0,  0,  0,  0],  # From 0 (NP): Can stay NP or enter C
    [1,  1,  1,  1,  0,  1,  1],  # From 1 (C):  Can go to NP, C, pd, E1, F, G (Cannot jump to E2 without E1)
    [0,  1,  1,  0,  0,  0,  0],  # From 2 (pd): Must stay pd or return to C
    [1,  1,  0,  1,  1,  1,  0],  # From 3 (E1): Can go to E2, return to C/NP, or derail to F
    [1,  1,  0,  1,  1,  0,  0],  # From 4 (E2): Can stay E2, revert to E1, or exit to C/NP
    [1,  1,  0,  0,  0,  1,  0],  # From 5 (F):  Can stay F or return to C/NP
    [1,  1,  0,  0,  0,  0,  1],  # From 6 (G):  Can stay G or return to C/NP
], dtype=np.float32)

EPG_FORBIDDEN_MASK = 1.0 - EPG_CANONICAL_ALLOWED


def compute_grammar_transition_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Differentiable biological grammar loss for dense sequence models.
    Penalizes adjacent-sample probability mass placed on forbidden state transitions
    (e.g., NP->pd, C->E2 without E1, pd->E1) plus temporal flicker.
    logits shape: (B, 7, L)
    """
    probs = F.softmax(logits, dim=1)  # (B, 7, L)
    p_t = probs[:, :, :-1]            # (B, 7, L-1)
    p_next = probs[:, :, 1:]          # (B, 7, L-1)

    # Compute batch-averaged empirical transition probability matrix: (B, 7, 7)
    # trans_prob[b, i, j] = mean_t( P(y_t = i) * P(y_{t+1} = j) )
    trans_prob = torch.einsum("bil,bjl->bij", p_t, p_next) / float(p_t.shape[-1])

    forbidden = torch.from_numpy(EPG_FORBIDDEN_MASK).to(logits.device)
    forbidden_penalty = torch.sum(trans_prob * forbidden.unsqueeze(0), dim=(1, 2)).mean()

    # Combine with mild total-variation smoothness to prevent rapid micro-oscillations
    smoothness_penalty = torch.mean(torch.abs(p_next - p_t))
    return 2.5 * forbidden_penalty + 0.05 * smoothness_penalty


def viterbi_decode_epg(
    log_probs: np.ndarray,
    fs: int = 100,
    step_samples: int = 10,
    self_transition_bonus: float = 3.5
) -> np.ndarray:
    """
    Fast canonical Viterbi decoder over neural network log-probabilities.
    Guarantees 100% compliance with EPG biological transition rules (C before pd, E1 before E2).
    Operates on 10-sample (0.1s) pooled blocks for instant decoding across 8-hour (2.88M sample) traces.
    log_probs: (num_classes, n_samples)
    """
    num_classes, n_samples = log_probs.shape
    if n_samples < step_samples:
        return np.argmax(log_probs, axis=0)

    # Pool log_probs into 0.1s blocks (step_samples = 10 at 100Hz) for ultra-fast DP
    n_blocks = n_samples // step_samples
    trimmed = log_probs[:, :n_blocks * step_samples]
    block_log_probs = trimmed.reshape(num_classes, n_blocks, step_samples).mean(axis=2).T  # (n_blocks, 7)

    # Build log-transition matrix with -inf (-1e9) on forbidden biological transitions
    log_trans = np.full((num_classes, num_classes), -1e9, dtype=np.float32)
    allowed_indices = np.where(EPG_CANONICAL_ALLOWED > 0.5)
    log_trans[allowed_indices] = 0.0
    for c in range(num_classes):
        log_trans[c, c] = self_transition_bonus

    dp = np.zeros((n_blocks, num_classes), dtype=np.float32)
    backpointers = np.zeros((n_blocks, num_classes), dtype=np.int32)

    # Recordings canonically start in NP (0) or C (1)
    init_bonus = np.array([0.5, 0.0, -5.0, -5.0, -5.0, -2.0, -2.0], dtype=np.float32)
    dp[0] = block_log_probs[0] + init_bonus

    # Forward Viterbi pass (vectorized across classes at each time step)
    for t in range(1, n_blocks):
        scores = dp[t - 1][:, None] + log_trans  # (from_c, to_c)
        backpointers[t] = np.argmax(scores, axis=0)
        dp[t] = block_log_probs[t] + np.max(scores, axis=0)

    # Backtrack globally optimal biological state sequence
    best_blocks = np.zeros(n_blocks, dtype=np.int64)
    best_blocks[-1] = int(np.argmax(dp[-1]))
    for t in range(n_blocks - 2, -1, -1):
        best_blocks[t] = backpointers[t + 1, best_blocks[t + 1]]

    # Expand back to full 100Hz sample resolution
    dense_preds = np.repeat(best_blocks, step_samples)
    if len(dense_preds) < n_samples:
        dense_preds = np.pad(dense_preds, (0, n_samples - len(dense_preds)), mode="edge")
    return dense_preds


class DiscoCNN1D(nn.Module):
    """Baseline sliding-window 1D-CNN modeled after DiscoEPG (1024-sample / 10.24s window classifier)."""
    def __init__(self, num_classes: int = 7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=9, stride=2, padding=12, dilation=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=9, stride=2, padding=12, dilation=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 64, kernel_size=9, stride=2, padding=12, dilation=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x).squeeze(-1)
        return self.classifier(feat)


class ConvBlock1D(nn.Module):
    """Double 1D convolution with residual shortcut and GroupNorm for stable time-series segmentation."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(8, out_ch),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class EPGUNet1D(nn.Module):
    """
    Dense sample-to-sample 1D U-Net for exact EPG waveform boundary segmentation.
    Input: (B, 1, L) -> Output: (B, num_classes, L)
    """
    def __init__(self, num_classes: int = 7, base_ch: int = 32):
        super().__init__()
        self.enc1 = ConvBlock1D(1, base_ch, kernel_size=7)
        self.enc2 = ConvBlock1D(base_ch, base_ch * 2, kernel_size=7)
        self.enc3 = ConvBlock1D(base_ch * 2, base_ch * 4, kernel_size=5, dilation=2)
        self.enc4 = ConvBlock1D(base_ch * 4, base_ch * 8, kernel_size=5, dilation=4)

        self.pool = nn.MaxPool1d(4, stride=4)
        self.bottleneck = ConvBlock1D(base_ch * 8, base_ch * 8, kernel_size=5, dilation=8)

        self.dec4 = ConvBlock1D(base_ch * 16, base_ch * 4)
        self.dec3 = ConvBlock1D(base_ch * 8, base_ch * 2)
        self.dec2 = ConvBlock1D(base_ch * 4, base_ch)
        self.dec1 = ConvBlock1D(base_ch * 2, base_ch)

        self.head = nn.Conv1d(base_ch, num_classes, kernel_size=1)

    def _upsample_concat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    """
    Hybrid 1D U-Net + Relative Positional Transformer Context Model.
    Combines sample-level U-Net features with a sequence-level Transformer Encoder
    so predictions obey long-range biological probing grammar.
    """
    def __init__(self, num_classes: int = 7, base_ch: int = 32, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.unet = EPGUNet1D(num_classes=num_classes, base_ch=base_ch)
        d_model = base_ch * 8

        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.pos_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.context_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.context_proj = nn.Conv1d(d_model, base_ch, kernel_size=1)
        self.fusion_head = nn.Sequential(
            ConvBlock1D(base_ch * 2, base_ch, kernel_size=5),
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


def build_model(arch: str, num_classes: int = 7) -> nn.Module:
    if arch == "disco_cnn":
        return DiscoCNN1D(num_classes=num_classes)
    elif arch == "unet1d":
        return EPGUNet1D(num_classes=num_classes)
    else:
        return ContextEPGNet(num_classes=num_classes)


def load_trained_checkpoint(ckpt_path: str, device: Optional[str] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = payload.get("arch", payload.get("config", {}).get("architecture", "context_unet"))
    model = build_model(arch, num_classes=7)
    model.load_state_dict(payload["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model, payload


def run_sliding_inference(
    model: nn.Module,
    voltage: np.ndarray,
    arch: str = "context_unet",
    fs: int = 100,
    window_samples: int = 12000,
    use_viterbi_grammar: bool = True,
    device: Optional[str] = None
) -> np.ndarray:
    """
    Runs inference on a full EPG recording. When `use_viterbi_grammar=True`, applies
    canonical EPG Viterbi decoding over the full recording log-probabilities so C->pd->C
    and E1->E2 biological order are strictly respected.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)
    v_norm = (voltage - np.mean(voltage)) / (np.std(voltage) + 1e-6)
    n_samples = len(v_norm)
    full_log_probs = np.zeros((7, n_samples), dtype=np.float32)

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
            chunk_size = max(1024, window_samples)
            for start in range(0, n_samples, chunk_size):
                chunk = v_norm[start:start + chunk_size]
                if len(chunk) < 512:
                    chunk_pad = np.pad(chunk, (0, 512 - len(chunk)))
                    tensor_in = torch.from_numpy(chunk_pad).float().unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(tensor_in)
                    lp = F.log_softmax(logits.squeeze(0), dim=0).cpu().numpy()[:, :len(chunk)]
                else:
                    tensor_in = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(tensor_in)
                    lp = F.log_softmax(logits.squeeze(0), dim=0).cpu().numpy()
                full_log_probs[:, start:start + len(chunk)] = lp

    if use_viterbi_grammar:
        return viterbi_decode_epg(full_log_probs, fs=fs)
    return np.argmax(full_log_probs, axis=0)