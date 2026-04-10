# PRD-02: Core Model

> Module: BASENJI | Priority: P0
> Depends on: PRD-01
> Status: In progress

## Objective

Implement a paper-driven EV-SpSegNet-compatible model path that preserves the architecture logic while remaining usable inside ANIMA.

## Context

Section 4.1 defines EV-SpSegNet as a U-shaped sparse event segmentation network using GDSCA modules, patch attention, and decoder skip fusion. Section 4.2 adds STC loss to bias the model toward spatiotemporally coherent target events.

## Acceptance Criteria

- [ ] A `PaperArchitectureSpec` encodes the model hyperparameters from the paper.
- [ ] A dense Phase 1 model mirrors the encoder-decoder stages and patch attention flow.
- [ ] A sparse CUDA reproduction path is planned explicitly for later.
- [ ] STC loss parameters `k=3`, `tau=5`, `gamma=2` are carried in config.
- [ ] Dummy forward pass returns voxel-aligned logits.

## Files To Create Or Evolve

| File | Purpose | Paper Ref |
|---|---|---|
| `src/anima_basenji/model.py` | architecture spec and dense baseline | Section 4.1 |
| `src/anima_basenji/losses.py` | future STC loss implementation | Section 4.2 |
| `tests/test_model.py` | forward pass smoke test | - |

## Inputs

- voxelized event tensor `[B, C, T, H, W]`

## Outputs

- voxel or event targetness logits

## Dependencies

- `torch`
- future sparse path: `spconv`, custom CUDA ops

## Test Plan

```bash
python -m anima_basenji --backend cpu --smoke
pytest tests/test_model.py -v
```
