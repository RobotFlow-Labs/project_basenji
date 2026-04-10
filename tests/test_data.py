from pathlib import Path

import numpy as np

from anima_basenji.config import load_config
from anima_basenji.data import EventVoxelizer, EvUavDataset, load_ev_uav_npz


def test_load_ev_uav_npz_and_voxelize(tmp_path: Path):
    evs_norm = np.array(
        [
            [0.1, 0.2, 0.0, 1.0, 1.0, 1.0],
            [0.2, 0.3, 0.5, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    ev_loc = np.array([[10, 20, 1], [15, 25, 4000]], dtype=np.float32)
    sample = tmp_path / "sample.npz"
    np.savez(sample, evs_norm=evs_norm, ev_loc=ev_loc)

    stream = load_ev_uav_npz(sample)
    cfg = load_config("configs/default.toml")
    voxel = EventVoxelizer(cfg.event).voxelize(stream)

    assert stream.num_events == 2
    assert voxel.shape == (4, cfg.event.time_bins, cfg.event.resolution[1], cfg.event.resolution[0])


def test_dataset_split_loader(tmp_path: Path):
    split = tmp_path / "train"
    split.mkdir(parents=True)
    np.savez(
        split / "sample_000.npz",
        evs_norm=np.array([[0.1, 0.1, 0.1, 1.0, 1.0, 1.0]], dtype=np.float32),
        ev_loc=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
    )
    dataset = EvUavDataset(tmp_path, split="train")
    assert len(dataset) == 1
    assert dataset[0].num_events == 1
