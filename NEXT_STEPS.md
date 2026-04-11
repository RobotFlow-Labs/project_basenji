# BASENJI — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: Event-based Tiny Object Detection: Benchmark and Baseline (EV-UAV).

## 1. Working Rules
- Work only inside `project_basenji/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[BASENJI]`
- Stage only `project_basenji/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING

> Last updated: 2026-04-11
> MVP Readiness: 65%

## Done
- [x] Read paper completely
- [x] Check reference repo (clone, deps, test run)
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Design module architecture (update PRD.md)
- [x] Implement Phase 1: scaffold + synthetic tests
- [x] PRD-04: Evaluation metrics (IoU, ACC, Pd, Fa, runtime profiler)
- [x] PRD-05: FastAPI service + dual Docker (CUDA/MLX)
- [x] PRD-06: ROS2 node, launch file, topic contract docs
- [x] PRD-07: STC loss, training script, export pipeline, ops docs
- [x] Infrastructure: anima_module.yaml, server paths, pyproject.toml v0.3.0

## In Progress
- [ ] Code review and cleanup

## TODO
- [ ] Write production-grade download_data.sh
- [ ] Stage EV-UAV dataset (Google Drive/Baidu)
- [ ] Stage UAVDT dataset
- [ ] Train on EV-UAV with paper hyperparameters (GPUs blocked by NIGHTHAWK mega dataset)
- [ ] Evaluate against paper metrics (IoU >= 52.5, ACC >= 62.0)
- [ ] Export: pth -> safetensors -> ONNX -> TensorRT FP16/FP32
- [ ] Push trained model to HuggingFace
- [ ] YOLO26 integration adapter
- [ ] Sparse CUDA reproduction path (spconv + custom ops)

## Blocking
- GPUs 2-7 occupied by NIGHTHAWK mega dataset generation (target: mid next week)
- Use GPUs 0 or 1 when training starts
- EV-UAV dataset not yet staged (needs Google Drive/Baidu download)

## Downloads Needed
- EV-UAV dataset — ~5GB — Google Drive/Baidu links in upstream repo README
- UAVDT dataset — ~15GB — uavdt.github.io

## 2. The Paper
- **Title**: Event-based Tiny Object Detection: A Benchmark Dataset and Baseline
- **Date**: ICCV 2025
- **ArXiv**: https://arxiv.org/abs/2506.23575
- **Repo**: https://github.com/ChenYichen9527/Ev-UAV
- **Compute**: GPU-NEED
- **Defense Score**: 34/50
- **Verification status**: USABLE_WITH_RED_FLAGS

## 3. Datasets

### Required for this paper
| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| EV-UAV | 147 sequences | upstream repo | npz | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |

### Check shared volume first
/mnt/forge-data/datasets/
Many datasets are shared across projects. Check before downloading.

## 4. Hardware
- **GPU Server**: 8x NVIDIA L4 (23GB each)
- **CUDA**: 12.8, PyTorch cu128
- **Artifacts**: /mnt/artifacts-datai/

## 5. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex BASENJI | Verified paper/repo/dataset, built Phase 1 scaffold | Patch CUDA reproduction path |
| 2026-04-11 | Opus Autopilot | Built full solution: eval, API, Docker, ROS2, STC loss, train, export, infra | Train when GPUs free |
