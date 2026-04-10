# PRD-01: Foundation And Config

> Module: BASENJI | Priority: P0
> Depends on: None
> Status: In progress

## Objective

Create the typed config, asset manifest, dataset contracts, and smoke-safe data pipeline required to build BASENJI without reopening the paper.

## Context

The paper defines EV-UAV as an event-by-event segmentation benchmark with 8-second windows and voxelized event point clouds. Section 3.2 describes the dataset format and Section 5.1 fixes the experimental setup.

## Acceptance Criteria

- [ ] `configs/default.toml`, `configs/debug.toml`, and `configs/paper.toml` are authoritative.
- [ ] EV-UAV `.npz` samples load through a typed dataset wrapper.
- [ ] Event voxelization preserves the paper’s `1 px x 1 px x 1 ms` framing assumptions.
- [ ] `ASSETS.md` reflects real availability, not placeholder status.
- [ ] Smoke test: `python -m anima_basenji --backend cpu --smoke` returns structured JSON.

## Files To Create Or Evolve

| File | Purpose | Paper Ref |
|---|---|---|
| `src/anima_basenji/config.py` | typed TOML config loader | Section 5.1 |
| `src/anima_basenji/data.py` | EV-UAV dataset and voxelizer | Section 3.2 |
| `ASSETS.md` | dataset and checkpoint manifest | README + Section 3 |
| `tests/test_config.py` | config smoke coverage | - |
| `tests/test_data.py` | EV-UAV sample and voxel coverage | - |

## Inputs

- EV-UAV `.npz` with `evs_norm`, `ev_loc`, labels, target ids
- shared dataset volume paths

## Outputs

- typed runtime config
- voxel grid tensor with shape `[C, T, H, W]`
- dataset asset report

## Dependencies

- `pydantic`
- `numpy`

## Test Plan

```bash
python -m anima_basenji --backend cpu --smoke
pytest tests/test_config.py tests/test_data.py -v
```
