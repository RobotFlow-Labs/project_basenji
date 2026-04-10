# BASENJI — Design & Implementation TODO

Paper: Event-based Tiny Object Detection: A Benchmark Dataset and Baseline (ICCV 2025)
ArXiv: https://arxiv.org/abs/2506.23575
Defense Score: 34/50 | Tier: T1

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo: https://github.com/ChenYichen9527/Ev-UAV
- [x] Run reference repo entrypoint and record failure mode
- [x] Identify gaps vs our hardware
- [x] Document: take / skip / adapt
- [x] Verdict: USABLE_WITH_RED_FLAGS

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose backbone models
- [x] Design config schema (Pydantic)
- [ ] Draw architecture diagram

## Phase 1 — Scaffold
- [x] pyproject.toml with dependencies
- [x] src/anima_basenji/ package structure
- [x] Config loading (TOML + Pydantic)
- [x] Synthetic test fixtures
- [x] Unit test skeleton
- [ ] Docker setup verification

## Phase 2 — Paper Reproduction
- [ ] Download reference dataset
- [ ] Patch upstream path assumptions and ops build
- [ ] Implement sparse CUDA reproduction path
- [ ] Verify STC loss against paper equations
- [ ] Train on reference dataset (GPU)
- [ ] Eval: match paper metrics (±5%)
- [ ] Document results in NEXT_STEPS.md

## Phase 3 — Hardware Adaptation
- [ ] Event prior to YOLO26 adapter
- [ ] Train on 1.8M mega UAV dataset
- [ ] Sensor data pipeline (ZED 2i / Unitree LiDAR)
- [ ] MLX port (Apple Silicon)
- [ ] CUDA optimization (Vast.ai GPU)
- [ ] Live inference test
- [ ] Performance benchmarks (FPS, latency, memory)

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container (extends wave10 base image)
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [ ] README.md finalized
- [ ] Shenzhen demo ready
*** Add File: /Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_basenji/ASSETS.md
# BASENJI — Asset Manifest

## Paper

- Title: Event-based Tiny Object Detection: A Benchmark Dataset and Baseline
- Venue: ICCV 2025
- ArXiv: 2506.23575
- Repo: https://github.com/ChenYichen9527/Ev-UAV
- Authors: Chen et al.

## Status

`ALMOST`

The scientific source is usable, but the reproduction path still needs CUDA-specific cleanup and dataset staging.

## Pretrained Weights

| Model | Size | Source | Planned Path | Status |
|---|---|---|---|---|
| EV-SpSegNet baseline | 4.0M params | upstream repo references local checkpoint only | `artifacts/checkpoints/evspsegnet-baseline.pt` | MISSING |
| YOLO26 UAV adapter | TBD | Wave-internal | `artifacts/checkpoints/yolo26-uav.pt` | BLOCKED |

## Datasets

| Dataset | Size | Split | Source | Planned Path | Status |
|---|---|---|---|---|---|
| EV-UAV | 147 sequences | train / val / test | Google Drive and Baidu Netdisk from upstream README | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/ev-uav/` | MISSING |
| 1.8M Mega UAV | ~1.8M images | internal | internal | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/mega-uav/` | UNCHECKED |
| VisDrone | ~10K images | standard | official VisDrone | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone/` | FOUND |
| UAVDT | ~80K frames | train / test | official UAVDT | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/uavdt/` | MISSING |
| DroneVehicle | optional | standard | official | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/dronevehicle/` | UNCHECKED |
| SeaDronesSee | optional | standard | official | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/seadronessee/` | UNCHECKED |

## Hyperparameters From Paper

| Param | Value | Paper Reference |
|---|---|---|
| input window | 8 seconds | Experimental Settings |
| voxel size | 1 px x 1 px x 1 ms | Experimental Settings |
| batch size | 1 | Experimental Settings |
| optimizer | Adam | Experimental Settings |
| epochs | 50 | Experimental Settings |
| STC `k` | 3 | Section 4.2 / Experimental Settings |
| STC `tau` | 5 | Section 4.2 / Experimental Settings |
| STC `gamma` | 2 | Experimental Settings |
| hardware | single RTX 3090 | Experimental Settings |

## Expected Metrics

| Benchmark | Metric | Paper Value | Our Target |
|---|---|---|---|
| EV-UAV test | IoU | 55.18 | >= 52.5 in faithful reproduction |
| EV-UAV test | ACC | 65.02 | >= 62.0 |
| EV-UAV test | Pd | 77.53 | >= 74.0 |
| EV-UAV test | Fa | 1.63e-4 | <= 2.5e-4 |
| EV-UAV test | runtime | 35.9 ms | <= 60 ms in dense Phase 1, <= 40 ms in sparse CUDA path |

## Key Risks

- Upstream repo has no packaged dependency manifest.
- CUDA sparse ops are mandatory for faithful reproduction.
- No publicly shared pretrained checkpoint was found.
- Exact annotation count differs between abstract and dataset section; track this in reporting.
