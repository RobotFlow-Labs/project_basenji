"""Paper-driven model spec and Phase 1 runnable baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .config import BasenjiConfig
from .device import BackendName, resolve_backend


@dataclass(frozen=True)
class PaperArchitectureSpec:
    input_channels: int
    width: int
    gds_branches: tuple[int, ...]
    stc_k: int
    stc_tau: int
    stc_gamma: int
    paper_runtime_ms: float

    @classmethod
    def from_config(cls, cfg: BasenjiConfig) -> "PaperArchitectureSpec":
        return cls(
            input_channels=cfg.model.input_channels,
            width=cfg.model.width,
            gds_branches=cfg.model.gds_branches,
            stc_k=cfg.model.stc_k,
            stc_tau=cfg.model.stc_tau,
            stc_gamma=cfg.model.stc_gamma,
            paper_runtime_ms=cfg.model.paper_runtime_ms,
        )


def _heuristic_targetness(voxel_grid: np.ndarray) -> np.ndarray:
    pos = voxel_grid[0]
    neg = voxel_grid[1]
    temporal = voxel_grid[2]
    density = voxel_grid[3]
    score = 0.40 * pos + 0.30 * neg + 0.20 * density + 0.10 * temporal
    maximum = float(score.max())
    if maximum > 0:
        score = score / maximum
    return score[None, ...].astype(np.float32)


def _build_torch_dense_model(spec: PaperArchitectureSpec):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DenseGDSCBlock(nn.Module):
        def __init__(self, channels: int, dilations: tuple[int, ...]) -> None:
            super().__init__()
            self.branches = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv3d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=False),
                        nn.BatchNorm3d(channels),
                        nn.ReLU(inplace=True),
                    )
                    for d in dilations
                ]
            )
            squeeze_channels = max(channels // 4, 1)
            self.fuse = nn.Conv3d(channels * len(dilations), channels, kernel_size=1)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Conv3d(channels, squeeze_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(squeeze_channels, channels, kernel_size=1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            merged = torch.cat([branch(x) for branch in self.branches], dim=1)
            fused = self.fuse(merged)
            gated = fused * self.se(fused)
            return x + gated

    class DensePatchAttention(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.pool = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), ceil_mode=True)
            self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=1, batch_first=True)
            self.proj = nn.Conv3d(channels, channels, kernel_size=1)

        def forward(self, x):
            pooled = self.pool(x)
            sequence = pooled.flatten(2).transpose(1, 2)
            attended, _ = self.attn(sequence, sequence, sequence)
            attended = attended.transpose(1, 2).reshape_as(pooled)
            upsampled = F.interpolate(
                self.proj(attended),
                size=x.shape[-3:],
                mode="trilinear",
                align_corners=False,
            )
            return x + upsampled

    class DenseEvSpSegNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            width = spec.width
            self.stem = nn.Sequential(
                nn.Conv3d(spec.input_channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(width),
                nn.ReLU(inplace=True),
            )
            self.enc1 = DenseGDSCBlock(width, spec.gds_branches)
            self.down1 = nn.Sequential(
                nn.Conv3d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(width * 2),
                nn.ReLU(inplace=True),
            )
            self.enc2 = DenseGDSCBlock(width * 2, spec.gds_branches)
            self.pa2 = DensePatchAttention(width * 2)
            self.down2 = nn.Sequential(
                nn.Conv3d(width * 2, width * 4, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(width * 4),
                nn.ReLU(inplace=True),
            )
            self.bottleneck = DenseGDSCBlock(width * 4, spec.gds_branches)
            self.pa3 = DensePatchAttention(width * 4)
            self.up2 = nn.Conv3d(width * 4, width * 2, kernel_size=1)
            self.dec2 = DenseGDSCBlock(width * 2, spec.gds_branches)
            self.up1 = nn.Conv3d(width * 2, width, kernel_size=1)
            self.dec1 = DenseGDSCBlock(width, spec.gds_branches)
            self.head = nn.Conv3d(width, 1, kernel_size=1)

        def forward(self, x):
            x1 = self.enc1(self.stem(x))
            x2 = self.pa2(self.enc2(self.down1(x1)))
            x3 = self.pa3(self.bottleneck(self.down2(x2)))
            y2 = F.interpolate(self.up2(x3), size=x2.shape[-3:], mode="trilinear", align_corners=False)
            y2 = self.dec2(y2 + x2)
            y1 = F.interpolate(self.up1(y2), size=x1.shape[-3:], mode="trilinear", align_corners=False)
            y1 = self.dec1(y1 + x1)
            return self.head(y1)

    return DenseEvSpSegNet()


def run_baseline(voxel_grid: np.ndarray, cfg: BasenjiConfig, backend: BackendName = "auto") -> dict[str, Any]:
    spec = PaperArchitectureSpec.from_config(cfg)
    info = resolve_backend(backend)

    if info.resolved in {"cuda", "cpu"} and info.torch_available:
        import torch

        model = _build_torch_dense_model(spec)
        tensor = torch.from_numpy(voxel_grid).unsqueeze(0)
        tensor = tensor.to(dtype=torch.float32)
        if info.resolved == "cuda":
            model = model.cuda()
            tensor = tensor.cuda()
        model.eval()
        with torch.no_grad():
            logits = model(tensor).detach().float().cpu().numpy()
        mode = "dense-paper-inspired"
    else:
        logits = _heuristic_targetness(voxel_grid)[None, ...]
        mode = "shape-safe-heuristic"

    return {
        "backend": info.resolved,
        "mode": mode,
        "spec": asdict(spec),
        "logits_shape": list(logits.shape),
        "logits_min": float(logits.min()),
        "logits_max": float(logits.max()),
        "paper_runtime_ms": spec.paper_runtime_ms,
    }
