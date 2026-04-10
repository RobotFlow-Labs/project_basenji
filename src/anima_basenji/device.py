"""Backend resolution helpers for MLX, CUDA, and CPU."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

BackendName = Literal["auto", "mlx", "cuda", "cpu"]


@dataclass(frozen=True)
class BackendInfo:
    requested: BackendName
    resolved: Literal["mlx", "cuda", "cpu"]
    torch_available: bool
    mlx_available: bool
    reason: str


def _probe_torch() -> tuple[bool, bool]:
    try:
        import torch
    except ImportError:
        return False, False
    return True, bool(torch.cuda.is_available())


def _probe_mlx() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_backend(requested: BackendName | None = None) -> BackendInfo:
    requested_backend = requested or os.environ.get("ANIMA_BACKEND", "auto")
    if requested_backend not in {"auto", "mlx", "cuda", "cpu"}:
        requested_backend = "auto"

    torch_available, cuda_available = _probe_torch()
    mlx_available = _probe_mlx()

    if requested_backend == "mlx":
        resolved = "mlx" if mlx_available else "cpu"
        reason = "explicit MLX request" if mlx_available else "MLX requested but unavailable"
    elif requested_backend == "cuda":
        resolved = "cuda" if cuda_available else "cpu"
        reason = "explicit CUDA request" if cuda_available else "CUDA requested but unavailable"
    elif requested_backend == "cpu":
        resolved = "cpu"
        reason = "explicit CPU request"
    else:
        if mlx_available:
            resolved = "mlx"
            reason = "auto-selected MLX because Apple Silicon runtime is available"
        elif cuda_available:
            resolved = "cuda"
            reason = "auto-selected CUDA because GPU runtime is available"
        else:
            resolved = "cpu"
            reason = "auto-selected CPU fallback"

    return BackendInfo(
        requested=requested_backend,
        resolved=resolved,
        torch_available=torch_available,
        mlx_available=mlx_available,
        reason=reason,
    )


def get_backend(requested: BackendName | None = None) -> Literal["mlx", "cuda", "cpu"]:
    return resolve_backend(requested).resolved


def get_device(requested: BackendName | None = None):
    info = resolve_backend(requested)
    if info.resolved == "mlx":
        return "mlx"
    try:
        import torch
    except ImportError:
        return info.resolved
    return torch.device(info.resolved)
