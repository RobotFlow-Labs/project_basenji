# BASENJI — Master PRD

## Metadata

- Module: BASENJI
- Status: Phase 1 in progress
- Version: 0.2.0
- Date: 2026-04-10
- Paper: Event-based Tiny Object Detection: A Benchmark Dataset and Baseline
- Venue: ICCV 2025
- ArXiv: https://arxiv.org/abs/2506.23575
- Repo: https://github.com/ChenYichen9527/Ev-UAV
- Compute: GPU-NEED
- Defense Score: 34/50
- Tier: T1

## Executive Summary

BASENJI turns the EV-UAV paper into an ANIMA-ready module for drone defense. The paper contributes two assets that matter for Wave-10:

1. a high-value event-camera UAV benchmark
2. a fast sparse-event baseline, EV-SpSegNet, that segments target-generated event trajectories

The module will preserve the paper-faithful event segmentation path for reproducibility on CUDA, while exposing an adaptation path that feeds event-derived priors into a YOLO26-oriented detection stack for the Shenzhen robot fair demo.

## Verification Outcome

### Confirmed

- The paper is real and publicly available on arXiv and ICCV Open Access.
- The official repo exists and contains training, test, dataset, model, and evaluation code.
- The dataset is advertised via both Baidu Netdisk and Google Drive.
- The reported baseline metrics are internally consistent with the ablations and runtime claims.

### Red Flags

- Project metadata in this module had the wrong title and publication date.
- The upstream repo hardcodes absolute filesystem paths.
- The upstream repo depends on `spconv` and custom CUDA/C++ ops, so it is not directly portable.
- The repo does not ship a standard environment file or requirements lock.
- A direct run of `reference/Ev-UAV/test.py` fails immediately because of the hardcoded config path.
- No independent reproduction was found in the initial search pass.

### Verdict

`USABLE_WITH_RED_FLAGS`

This paper is good enough to build from, but CTO review is warranted before committing to full reproduction schedule promises.

## What We Take

- EV-UAV dataset conventions and event representation
- paper-faithful EV-SpSegNet architecture stages
- STC loss formulation and hyperparameters
- evaluation targets: IoU, ACC, Pd, Fa, runtime
- event-first formulation for tiny UAV sensing in adverse lighting

## What We Skip

- direct reuse of the brittle upstream training scripts
- vendor-specific path assumptions
- mandatory dependence on upstream custom ops for Phase 1
- any non-UAV task branches outside drone defense

## What We Adapt

- YOLO26 integration as the Wave-10 detector-facing interface
- dual compute runtime with `mlx|cuda|cpu`
- ANIMA-friendly config, CLI, and task decomposition
- synthetic smoke path for development before dataset gate opens

## Architecture Summary

### Paper-Faithful Core

- Input: raw event streams stored as EV-UAV `.npz`
- Representation: voxelized event point cloud over an 8 second window
- Model family: U-shaped event segmentation network
- Key blocks: GDSCA, patch attention, STC loss
- Output: per-event or per-voxel target likelihood

### Wave-10 Adaptation

- Event voxelizer and targetness maps become reusable priors
- Downstream adapter emits YOLO26-friendly detection cues
- ROS2 and service APIs expose unified prediction interfaces

## Paper Numbers That Drive This PRD

- sequences: `147`
- average target size: `6.8 x 5.4 px`
- training recipe: batch size `1`, Adam, `50` epochs
- STC hyperparameters: `k=3`, `tau=5`, `gamma=2`
- hardware in paper: single RTX 3090
- best reported test metrics: `IoU 55.18`, `ACC 65.02`, `Pd 77.53`, `Fa 1.63e-4`, runtime `35.9 ms`

## Datasets

| Dataset | Role | Status | Notes |
|---|---|---|---|
| EV-UAV | paper reproduction | remote-only | Google Drive/Baidu links in upstream repo |
| 1.8M Mega UAV | Wave adaptation | internal | not touched yet |
| VisDrone | detector adaptation | staged | found under shared volume staging |
| UAVDT | detector adaptation | missing in shared volume | must be staged later |
| DroneVehicle | optional adaptation | not checked | phase 3+ |
| SeaDronesSee | optional adaptation | not checked | phase 3+ |

## Phases

### Phase 1

- correct metadata
- verify paper and repo
- write ANIMA planning suite
- implement config, device, dataset, voxelizer, runnable smoke pipeline

### Phase 2

- clean CUDA reproduction path
- patch upstream assumptions
- train and evaluate against EV-UAV metrics

### Phase 3

- integrate YOLO26-facing event prior bridge
- add MLX-friendly approximation/runtime path
- adapt datasets for Wave-10 stack

### Phase 4

- ROS2 node
- Docker serving
- simulator hooks
- production reports and export path

## Success Criteria

- BASENJI has a truthful build manual and task graph
- a smoke pipeline runs through config -> data -> voxelization -> model stub on `cpu`, `cuda`, and `mlx`
- a paper-faithful CUDA path is specified clearly enough to implement without reopening the paper
- the module documents why YOLO26 is an adaptation target rather than the paper’s native baseline

## Dependencies

- Wave-internal YOLO26 base weights or interface contract
- shared dataset volume staging
- optional GPU server access for full reproduction

## Decision Log

- Decision: keep EV-SpSegNet as the scientific baseline
- Decision: do not collapse the paper into “YOLO but events”
- Decision: treat YOLO26 as a downstream integration layer
- Decision: build a dense, ANIMA-safe Phase 1 scaffold before sparse-op reproduction
