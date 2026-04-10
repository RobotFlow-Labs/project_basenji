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
- 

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
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO format | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |

### Check shared volume first
/Volumes/AIFlowDev/RobotFlowLabs/datasets/
Many datasets are shared across projects. Check before downloading.

### Download
`bash scripts/download_data.sh`

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (clone, deps, test run)
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [ ] Write production-grade download_data.sh
- [x] Design module architecture (update PRD.md)
- [x] Implement Phase 1: scaffold + synthetic tests
- [ ] Implement Phase 2: reproduce on reference dataset
- [ ] Implement Phase 3: adapt to our hardware
- [ ] Implement Phase 4: integration (ROS2 + Simulator + Docker)

## 6a. Verification Notes

- The upstream project title and date in local docs were wrong and have been corrected.
- The paper is ICCV 2025 and the repo is real.
- Upstream `test.py` fails without patching because `configs/configs.py` hardcodes `/media/admin1/123/ev-spsegnet_github/configs/evisseg_evuav.yaml`.
- Upstream code requires `spconv` and custom CUDA/C++ ops, so it is not directly usable on MLX.
- Shared dataset volume currently contains staged `visdrone`, but EV-UAV and UAVDT were not found there.
- No independent reproduction was found during the initial pass. This should be flagged for CTO review, but it is not a kill condition.

## 7. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex BASENJI | Verified paper/repo/dataset availability, corrected metadata, generated ANIMA planning suite, built Phase 1 config/data/model scaffold | Patch CUDA reproduction path, wire real EV-UAV download gate, start paper-faithful training runner |
