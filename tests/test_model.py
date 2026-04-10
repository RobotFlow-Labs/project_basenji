import numpy as np

from anima_basenji.config import load_config
from anima_basenji.model import run_baseline


def test_baseline_returns_shape_summary():
    cfg = load_config("configs/default.toml")
    voxel = np.zeros((4, cfg.event.time_bins, cfg.event.resolution[1], cfg.event.resolution[0]), dtype=np.float32)
    result = run_baseline(voxel, cfg=cfg, backend="cpu")
    assert result["logits_shape"][0] == 1
    assert result["logits_shape"][1] == 1
