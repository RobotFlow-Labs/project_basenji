"""High-level BASENJI smoke pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import BackendName, load_config
from .data import EventVoxelizer, EvUavDataset, load_ev_uav_npz, make_synthetic_event_stream
from .model import run_baseline


def run_smoke(
    config_path: str | Path | None = None,
    backend: BackendName = "auto",
    sample_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
    split: str = "train",
    index: int = 0,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    voxelizer = EventVoxelizer(cfg.event)

    if sample_path is not None:
        stream = load_ev_uav_npz(sample_path)
        source_mode = "sample"
    elif dataset_root is not None:
        dataset = EvUavDataset(dataset_root, split=split)
        stream = dataset[index]
        source_mode = "dataset"
    else:
        stream = make_synthetic_event_stream()
        source_mode = "synthetic"

    voxel = voxelizer.voxelize(stream)
    result = run_baseline(voxel, cfg=cfg, backend=backend)
    result.update(
        {
            "source_mode": source_mode,
            "source": str(stream.source),
            "num_events": stream.num_events,
            "voxel_shape": list(voxel.shape),
            "paper_title": cfg.paper.title,
        }
    )
    return result
