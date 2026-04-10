# PRD-07: Production Hardening

> Module: BASENJI | Priority: P2
> Depends on: PRD-04, PRD-05, PRD-06
> Status: Not started

## Objective

Prepare BASENJI for reliable deployment, monitoring, and handoff into the Shenzhen demo stack.

## Context

The paper demonstrates promising runtime on a single RTX 3090, but production use needs repeatable exports, monitoring, and fallback behavior.

## Acceptance Criteria

- [ ] Failure modes are explicit for missing data, missing weights, and unavailable backends.
- [ ] Export path is defined for reproducible checkpoints and downstream adapters.
- [ ] Shenzhen demo constraints are written down.
- [ ] CTO review items remain visible in the final report.

## Files To Create Or Evolve

| File | Purpose |
|---|---|
| `TRAINING_REPORT.md` | reproduction and deployment log |
| `docs/ops.md` | runtime and failure playbook |
| `artifacts/manifest.json` | build artifact index |

## Test Plan

```bash
python -m anima_basenji --backend cpu --smoke
python -m anima_basenji --backend cuda --smoke
```
