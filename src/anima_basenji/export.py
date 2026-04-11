"""BASENJI export pipeline — pth -> safetensors -> ONNX -> TensorRT.

Usage:
    python -m anima_basenji.export --checkpoint /path/to/best.pth --output-dir /mnt/artifacts-datai/exports/project_basenji
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .config import load_config
from .model import PaperArchitectureSpec, _build_torch_dense_model
from .version import __version__

PROJECT = "project_basenji"
ARTIFACTS = "/mnt/artifacts-datai"


def export_safetensors(state_dict: dict, output_path: Path) -> Path | None:
    """Export model weights as safetensors format. Returns None if unavailable."""
    try:
        from safetensors.torch import save_file

        save_file(state_dict, str(output_path))
        print(f"[EXPORT] safetensors: {output_path}")
        return output_path
    except ImportError:
        print("[EXPORT] safetensors not installed, skipping")
        return None


def export_onnx(
    model: "torch.nn.Module",
    input_shape: tuple[int, ...],
    output_path: Path,
    device: str = "cpu",
) -> Path:
    """Export model to ONNX format."""
    model.eval()
    dummy = torch.randn(1, *input_shape, device=device)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["event_voxel"],
        output_names=["targetness_logits"],
        dynamic_axes={
            "event_voxel": {0: "batch"},
            "targetness_logits": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"[EXPORT] ONNX: {output_path}")
    return output_path


def export_tensorrt(onnx_path: Path, output_path: Path, fp16: bool = True) -> Path | None:
    """Export ONNX to TensorRT engine. Returns None if unavailable or failed."""
    try:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(f"[TRT ERROR] {parser.get_error(i)}")
                return None

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        engine = builder.build_serialized_network(network, config)
        if engine:
            output_path.write_bytes(engine)
            print(f"[EXPORT] TensorRT {'FP16' if fp16 else 'FP32'}: {output_path}")
            return output_path
        else:
            print("[EXPORT] TensorRT build failed")
            return None
    except ImportError:
        print("[EXPORT] TensorRT not installed, skipping TRT export")
        return None


def build_model_card(
    spec: PaperArchitectureSpec,
    exports: list[str],
    metrics: dict[str, Any] | None = None,
) -> str:
    """Generate HuggingFace model card."""
    card = f"""---
library_name: anima-basenji
tags:
  - event-camera
  - uav-detection
  - segmentation
  - anima
  - wave10
  - wardog
license: apache-2.0
---

# ANIMA BASENJI — Event-based Tiny Object Detection

Paper: *Event-based Tiny Object Detection: A Benchmark Dataset and Baseline* (ICCV 2025)

## Model Details

- Architecture: EV-SpSegNet (dense Phase 1 baseline)
- Input: 4-channel event voxel grid (C, T, H, W)
- Output: Targetness logits (1, T, H, W)
- Parameters: ~{spec.input_channels * spec.width * 48:,} (estimated)
- STC Loss: k={spec.stc_k}, tau={spec.stc_tau}, gamma={spec.stc_gamma}

## Available Formats

{chr(10).join(f'- {e}' for e in exports)}

## Usage

```python
from anima_basenji.config import load_config
from anima_basenji.model import run_baseline

cfg = load_config("configs/default.toml")
result = run_baseline(voxel_grid, cfg=cfg, backend="cuda")
```

## Version

{__version__}
"""
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description="BASENJI export pipeline")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--output-dir", default=f"{ARTIFACTS}/exports/{PROJECT}")
    parser.add_argument("--skip-trt", action="store_true", help="Skip TensorRT export")
    args = parser.parse_args()

    cfg = load_config(args.config)
    spec = PaperArchitectureSpec.from_config(cfg)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = _build_torch_dense_model(spec)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    input_shape = (cfg.model.input_channels, cfg.event.time_bins, cfg.event.resolution[1], cfg.event.resolution[0])
    exports = []

    # 1. Save pth copy
    pth_path = out / f"{PROJECT}_best.pth"
    torch.save(ckpt, pth_path)
    exports.append(f"PyTorch: {pth_path.name}")

    # 2. safetensors
    st_path = out / f"{PROJECT}_best.safetensors"
    if export_safetensors(model.state_dict(), st_path):
        exports.append(f"safetensors: {st_path.name}")

    # 3. ONNX
    onnx_path = out / f"{PROJECT}.onnx"
    export_onnx(model, input_shape, onnx_path)
    exports.append(f"ONNX: {onnx_path.name}")

    # 4. TensorRT
    if not args.skip_trt:
        trt_fp16 = out / f"{PROJECT}_fp16.engine"
        if export_tensorrt(onnx_path, trt_fp16, fp16=True):
            exports.append(f"TensorRT FP16: {trt_fp16.name}")

        trt_fp32 = out / f"{PROJECT}_fp32.engine"
        if export_tensorrt(onnx_path, trt_fp32, fp16=False):
            exports.append(f"TensorRT FP32: {trt_fp32.name}")

    # 5. Model card
    card = build_model_card(spec, exports)
    (out / "README.md").write_text(card)
    exports.append("README.md (model card)")

    # Manifest
    manifest = {
        "project": PROJECT,
        "version": __version__,
        "exports": exports,
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n[BASENJI] Export complete: {out}")
    for e in exports:
        print(f"  {e}")


if __name__ == "__main__":
    main()
