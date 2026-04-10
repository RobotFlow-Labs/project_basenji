# PRD-03: Inference Pipeline

> Module: BASENJI | Priority: P0
> Depends on: PRD-02
> Status: In progress

## Objective

Provide a CLI and pipeline layer that can load samples, voxelize events, resolve the backend, and produce targetness outputs.

## Context

The paper benchmarks 8-second event windows and reports real runtime in milliseconds. BASENJI needs a reproducible inference entry point before training or ROS2 integration can happen.

## Acceptance Criteria

- [ ] `python -m anima_basenji` supports `--backend`, `--sample`, `--dataset-root`, and `--split`.
- [ ] Synthetic inference works without dataset access.
- [ ] Real EV-UAV `.npz` inference works once data is staged.
- [ ] Output is structured JSON suitable for service wrapping.
- [ ] Backend selection is explicit and observable in output.

## Files To Create Or Evolve

| File | Purpose | Paper Ref |
|---|---|---|
| `src/anima_basenji/pipeline.py` | orchestration from data to model | Section 5.1 |
| `src/anima_basenji/__main__.py` | CLI entry | - |
| `src/anima_basenji/device.py` | backend resolution | Wave rule |

## Inputs

- config path
- backend selection
- optional EV-UAV sample or split root

## Outputs

- JSON summary of backend, source, voxel shape, and logits shape

## Test Plan

```bash
python -m anima_basenji --backend cpu --smoke
python -m anima_basenji --backend cuda --smoke
ANIMA_BACKEND=mlx python -m anima_basenji --smoke
```
