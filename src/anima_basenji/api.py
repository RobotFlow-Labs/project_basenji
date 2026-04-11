"""BASENJI FastAPI service — /health, /ready, /predict endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import load_config
from .data import EventVoxelizer, make_synthetic_event_stream
from .device import resolve_backend
from .model import run_baseline
from .version import __version__

app = FastAPI(
    title="ANIMA BASENJI",
    description="Event-based Tiny Object Detection — EV-UAV paper reproduction",
    version=__version__,
)

_config_path = os.environ.get("BASENJI_CONFIG", "configs/default.toml")
_backend_override = os.environ.get("ANIMA_BACKEND", "auto")


class HealthResponse(BaseModel):
    status: str
    version: str
    module: str = "BASENJI"


class ReadyResponse(BaseModel):
    ready: bool
    backend: str
    reason: str
    torch_available: bool
    mlx_available: bool


class PredictRequest(BaseModel):
    source: str = "synthetic"
    sample_path: str | None = None
    threshold: float = 0.5


class PredictResponse(BaseModel):
    backend: str
    mode: str
    source_mode: str
    num_events: int
    logits_shape: list[int]
    logits_min: float
    logits_max: float


def _validate_sample_path(sample_path: str) -> Path:
    """Validate and confine sample_path to prevent path traversal."""
    cfg = load_config(_config_path)
    allowed_root = Path(cfg.paths.dataset_volume).resolve()
    requested = Path(sample_path).resolve()
    if ".." in Path(sample_path).parts:
        raise ValueError("Path traversal not allowed")
    if not str(requested).startswith(str(allowed_root)):
        raise ValueError(f"Sample path must be under {allowed_root}")
    if not requested.suffix == ".npz":
        raise ValueError("Only .npz files are accepted")
    return requested


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.get("/ready", response_model=ReadyResponse)
def ready() -> ReadyResponse:
    info = resolve_backend(_backend_override)
    return ReadyResponse(
        ready=True,
        backend=info.resolved,
        reason=info.reason,
        torch_available=info.torch_available,
        mlx_available=info.mlx_available,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        cfg = load_config(_config_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Config load failed: {e}") from e

    voxelizer = EventVoxelizer(cfg.event)

    if req.source == "synthetic" or req.sample_path is None:
        stream = make_synthetic_event_stream()
        source_mode = "synthetic"
    else:
        from .data import load_ev_uav_npz

        try:
            validated_path = _validate_sample_path(req.sample_path)
            stream = load_ev_uav_npz(validated_path)
            source_mode = "sample"
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to load sample: {e}") from e

    voxel = voxelizer.voxelize(stream)
    result = run_baseline(voxel, cfg=cfg, backend=_backend_override)
    result["source_mode"] = source_mode
    result["num_events"] = stream.num_events
    return result
