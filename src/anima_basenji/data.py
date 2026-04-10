"""EV-UAV data structures and voxelization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import EventConfig


@dataclass(frozen=True)
class EventStream:
    evs_norm: np.ndarray
    ev_loc: np.ndarray
    seg_label: np.ndarray
    idx: np.ndarray
    source: Path

    @property
    def num_events(self) -> int:
        return int(self.ev_loc.shape[0])


def load_ev_uav_npz(path: str | Path) -> EventStream:
    source = Path(path)
    blob = np.load(source)
    evs_norm = blob["evs_norm"]
    ev_loc = blob["ev_loc"]
    return EventStream(
        evs_norm=evs_norm[:, 0:4].astype(np.float32),
        ev_loc=ev_loc.astype(np.float32),
        seg_label=evs_norm[:, 4].astype(np.float32),
        idx=evs_norm[:, 5].astype(np.int32),
        source=source,
    )


class EvUavDataset:
    def __init__(self, root: str | Path, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split
        self.split_root = self.root / split
        if not self.split_root.exists():
            raise FileNotFoundError(f"Missing split directory: {self.split_root}")
        self.files = sorted(self.split_root.glob("*.npz"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> EventStream:
        return load_ev_uav_npz(self.files[index])

    def __iter__(self) -> Iterator[EventStream]:
        for path in self.files:
            yield load_ev_uav_npz(path)


@dataclass(frozen=True)
class SyntheticSampleConfig:
    resolution: tuple[int, int] = (346, 260)
    window_ms: int = 8000
    num_target_events: int = 512
    num_noise_events: int = 2048
    seed: int = 7


def make_synthetic_event_stream(cfg: SyntheticSampleConfig = SyntheticSampleConfig()) -> EventStream:
    rng = np.random.default_rng(cfg.seed)
    width, height = cfg.resolution

    target_t = np.linspace(0, cfg.window_ms - 1, cfg.num_target_events, dtype=np.float32)
    target_x = np.linspace(width * 0.15, width * 0.85, cfg.num_target_events, dtype=np.float32)
    target_y = np.linspace(height * 0.25, height * 0.75, cfg.num_target_events, dtype=np.float32)
    target_p = np.ones(cfg.num_target_events, dtype=np.float32)

    noise_t = rng.uniform(0, cfg.window_ms - 1, size=cfg.num_noise_events).astype(np.float32)
    noise_x = rng.uniform(0, width - 1, size=cfg.num_noise_events).astype(np.float32)
    noise_y = rng.uniform(0, height - 1, size=cfg.num_noise_events).astype(np.float32)
    noise_p = rng.integers(0, 2, size=cfg.num_noise_events).astype(np.float32)

    xs = np.concatenate([target_x, noise_x]).astype(np.float32)
    ys = np.concatenate([target_y, noise_y]).astype(np.float32)
    ts = np.concatenate([target_t, noise_t]).astype(np.float32)
    ps = np.concatenate([target_p, noise_p]).astype(np.float32)
    labels = np.concatenate(
        [np.ones(cfg.num_target_events, dtype=np.float32), np.zeros(cfg.num_noise_events, dtype=np.float32)]
    )
    names = np.concatenate(
        [np.ones(cfg.num_target_events, dtype=np.int32), np.zeros(cfg.num_noise_events, dtype=np.int32)]
    )

    ev_loc = np.stack([xs, ys, ts], axis=1)
    evs_norm = np.stack(
        [
            xs / max(width - 1, 1),
            ys / max(height - 1, 1),
            ts / max(cfg.window_ms - 1, 1),
            ps,
            labels,
            names,
        ],
        axis=1,
    )
    return EventStream(
        evs_norm=evs_norm[:, 0:4],
        ev_loc=ev_loc,
        seg_label=labels,
        idx=names,
        source=Path("synthetic://ev-uav"),
    )


class EventVoxelizer:
    def __init__(self, cfg: EventConfig) -> None:
        self.cfg = cfg
        self.width, self.height = cfg.resolution

    def voxelize(self, stream: EventStream) -> np.ndarray:
        channels = 4
        voxel = np.zeros((channels, self.cfg.time_bins, self.height, self.width), dtype=np.float32)

        xs = np.clip(stream.ev_loc[:, 0].astype(np.int32), 0, self.width - 1)
        ys = np.clip(stream.ev_loc[:, 1].astype(np.int32), 0, self.height - 1)
        ts = np.clip(stream.ev_loc[:, 2], 0, self.cfg.window_ms - 1)
        bins = np.minimum(
            (ts / max(self.cfg.window_ms, 1) * self.cfg.time_bins).astype(np.int32),
            self.cfg.time_bins - 1,
        )
        polarity = np.clip(np.rint(stream.evs_norm[:, 3]).astype(np.int32), 0, 1)

        np.add.at(voxel[0], (bins[polarity == 1], ys[polarity == 1], xs[polarity == 1]), 1.0)
        np.add.at(voxel[1], (bins[polarity == 0], ys[polarity == 0], xs[polarity == 0]), 1.0)
        np.add.at(voxel[2], (bins, ys, xs), ts / max(self.cfg.window_ms, 1))
        np.add.at(voxel[3], (bins, ys, xs), 1.0)

        peak = float(voxel.max())
        if peak > 0:
            voxel /= peak
        return voxel
