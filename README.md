<p align="center">
  <img src="assets/hero.png" alt="BASENJI Hero" width="100%">
</p>

# ANIMA BASENJI — Wave 10 WARDOG

> **Paper**: Event-based Tiny Object Detection: A Benchmark Dataset and Baseline
> **Venue**: ICCV 2025
> **ArXiv**: https://arxiv.org/abs/2506.23575
> **GitHub**: https://github.com/ChenYichen9527/Ev-UAV
> **Defense Score**: 34/50 | **Tier**: T1
> **Wave**: 10 — WARDOG (War Dog Breeds)
> **Focus**: UAV/Drone Defense for Shenzhen Robot Fair

## Status

BASENJI is in Phase 1. The paper and reference repo are real, but the upstream code is not turnkey:

- the repo hardcodes absolute paths
- the training stack depends on `spconv` and custom CUDA/C++ ops
- the published code is CUDA-only and cannot be used directly for MLX
- no independent reproduction was found during the initial pass

This module therefore uses a two-track plan:

1. reproduce the paper faithfully on CUDA with a cleaned ANIMA wrapper
2. adapt the event representation into a YOLO26-compatible downstream detection path for Wave-10 integration

## Verified Paper Facts

- EV-UAV contains 147 sequences
- the paper reports more than 2.3 million event-level annotations in the abstract and over 20.3 million target events in the dataset section
- the average target size is 6.8 x 5.4 pixels
- the baseline is EV-SpSegNet, a sparse event point-cloud segmentation network with GDSCA modules, patch attention, and STC loss
- reported best test metrics are IoU `55.18`, ACC `65.02`, Pd `77.53`, Fa `1.63e-4`, runtime `35.9 ms`

## Quick Start

```bash
uv pip install -e ".[dev]"
python -m anima_basenji --backend cpu --smoke
python -m anima_basenji --backend cuda --smoke
ANIMA_BACKEND=mlx python -m anima_basenji --smoke
```

## Project Layout

```text
project_basenji/
├── ASSETS.md
├── PRD.md
├── NEXT_STEPS.md
├── MODULE_TODO.md
├── prds/
├── tasks/
├── src/anima_basenji/
├── tests/
├── configs/
├── scripts/
└── papers/
```

## Dual Compute Policy

All BASENJI entry points accept `--backend mlx|cuda|cpu|auto`.

- `cuda` is the reproduction backend for the paper-faithful model path
- `mlx` is the Apple Silicon adaptation path
- `cpu` is the smoke-test and CI-safe path

## Notes On YOLO26

The paper itself is not a YOLO detector. BASENJI uses YOLO26 only as the Wave-10 integration target:

- paper-faithful core: EV-SpSegNet-style event segmentation
- Wave adaptation: event-to-detection bridge feeding a YOLO26-compatible interface

## License

Research use only. Respect upstream dataset and code licenses before distribution.
