"""Typed config loader for BASENJI."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

from pydantic import BaseModel, Field


from .device import BackendName  # canonical definition in device.py


class ProjectConfig(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperConfig(BaseModel):
    title: str
    venue: str = ""
    arxiv_id: str
    github: str
    dataset_name: str = "EV-UAV"


class ComputeConfig(BaseModel):
    backend: BackendName = "auto"
    batch_size_mlx: int = 4
    batch_size_cuda: int = 16
    batch_size_cpu: int = 1


class Yolo26Config(BaseModel):
    model: str
    finetuned: str
    imgsz: int = 640


class EventConfig(BaseModel):
    window_ms: int = 8000
    resolution: tuple[int, int] = (346, 260)
    time_bins: int = 32
    max_events_train: int = 700_000
    voxel_size: tuple[int, int, int] = (1, 1, 1)


class ModelConfig(BaseModel):
    input_channels: int = 4
    width: int = 12
    gds_branches: tuple[int, ...] = (1, 2, 3, 4)
    stc_k: int = 3
    stc_tau: int = 5
    stc_gamma: int = 2
    paper_runtime_ms: float = 35.9


class TrainingConfig(BaseModel):
    epochs: int = 100
    lr: float = 0.001
    optimizer: str = "adam"


class PathsConfig(BaseModel):
    dataset_volume: Path
    papers: Path


class BasenjiConfig(BaseModel):
    project: ProjectConfig
    paper: PaperConfig
    compute: ComputeConfig
    yolo26: Yolo26Config
    event: EventConfig
    model: ModelConfig
    training: TrainingConfig
    paths: PathsConfig
    source_path: Path = Field(default_factory=Path.cwd)

    @property
    def default_backend(self) -> BackendName:
        return self.compute.backend


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Merge overlay into base, recursing into nested dicts."""
    merged = base.copy()
    for key, value in overlay.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> BasenjiConfig:
    config_path = Path(path or "configs/default.toml")
    # Always load default.toml as base, then overlay the requested config
    default_path = config_path.parent / "default.toml"
    if default_path.exists() and config_path.name != "default.toml":
        base = tomllib.loads(default_path.read_text())
        overlay = tomllib.loads(config_path.read_text())
        raw = _deep_merge(base, overlay)
    else:
        raw = tomllib.loads(config_path.read_text())
    raw["source_path"] = config_path
    return BasenjiConfig.model_validate(raw)
