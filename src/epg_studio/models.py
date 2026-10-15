import os
from typing import Tuple, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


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

        # Depthwise convolutional positional encoding so tokens carry relative temporal order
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
        # Add relative positional encoding in bottleneck token space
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
    device: Optional[str] = None
) -> np.ndarray:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)
    v_norm = (voltage - np.mean(voltage)) / (np.std(voltage) + 1e-6)
    n_samples = len(v_norm)
    dense_preds = np.zeros(n_samples, dtype=np.int64)

    with torch.no_grad():
        if arch == "disco_cnn":
            win_size = 1024
            for start in range(0, n_samples, win_size):
                chunk = v_norm[start:start + win_size]
                if len(chunk) < win_size:
                    chunk = np.pad(chunk, (0, win_size - len(chunk)))
                tensor_in = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(0).to(device)
                logits = model(tensor_in)
                pred_cls = int(torch.argmax(logits, dim=-1).item())
                dense_preds[start:min(n_samples, start + win_size)] = pred_cls
        else:
            chunk_size = max(1024, window_samples)
            for start in range(0, n_samples, chunk_size):
                chunk = v_norm[start:start + chunk_size]
                if len(chunk) < 512:
                    chunk_pad = np.pad(chunk, (0, 512 - len(chunk)))
                    tensor_in = torch.from_numpy(chunk_pad).float().unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(tensor_in)
                    preds = torch.argmax(logits.squeeze(0), dim=0).cpu().numpy()[:len(chunk)]
                else:
                    tensor_in = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(tensor_in)
                    preds = torch.argmax(logits.squeeze(0), dim=0).cpu().numpy()
                dense_preds[start:start + len(chunk)] = preds

    return dense_preds