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
