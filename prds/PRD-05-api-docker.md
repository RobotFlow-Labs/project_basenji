# PRD-05: API And Docker

> Module: BASENJI | Priority: P1
> Depends on: PRD-03
> Status: Not started

## Objective

Expose BASENJI through a service boundary that is usable by ANIMA stacks and demo tooling.

## Context

The paper is research code only. Wave-10 needs a containerized service boundary with health and prediction endpoints.

## Acceptance Criteria

- [ ] FastAPI wrapper exposes `/health`, `/ready`, and `/predict`.
- [ ] Docker image runs the smoke pipeline by default.
- [ ] Service can select `cpu`, `cuda`, or `mlx` through env/config.
- [ ] API output keeps paper metrics and backend info visible.

## Files To Create Or Evolve

| File | Purpose |
|---|---|
| `src/anima_basenji/api.py` | HTTP service |
| `docker/Dockerfile` | container image |
| `docker/docker-compose.yml` | local orchestration |

## Test Plan

```bash
docker compose up --build
curl localhost:8000/health
```
