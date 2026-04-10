# PRD-04: Evaluation And Benchmarks

> Module: BASENJI | Priority: P1
> Depends on: PRD-03
> Status: Not started

## Objective

Measure BASENJI against EV-UAV using the same metric family reported by the paper: IoU, ACC, Pd, Fa, and runtime.

## Context

Section 5.2 compares EV-SpSegNet against frame-based, event-based, and point-cloud baselines. The paper’s headline result is IoU `55.18` with runtime `35.9 ms`.

## Acceptance Criteria

- [ ] Evaluation code computes IoU, ACC, Pd, and Fa.
- [ ] Runtime benchmarking is captured separately for dense Phase 1 and sparse CUDA paths.
- [ ] A report compares BASENJI results with the paper table.
- [ ] Metric mismatches are explained, not hidden.

## Files To Create Or Evolve

| File | Purpose | Paper Ref |
|---|---|---|
| `src/anima_basenji/eval.py` | ANIMA-native evaluation code | Section 5.2 |
| `reports/reproduction.md` | benchmark comparison report | Table 2 |
| `tests/test_eval.py` | metric correctness checks | - |

## Success Thresholds

- IoU >= 52.5
- ACC >= 62.0
- Pd >= 74.0
- Fa <= 2.5e-4

## Test Plan

```bash
pytest tests/test_eval.py -v
python -m anima_basenji.eval --dataset-root /path/to/ev-uav --split test
```
