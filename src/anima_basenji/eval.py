"""BASENJI evaluation — IoU, ACC, Pd, Fa metrics from EV-UAV paper (Section 5.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SegmentationMetrics:
    """Paper metrics: IoU, ACC, Pd (probability of detection), Fa (false alarm rate)."""

    iou: float = 0.0
    acc: float = 0.0
    pd: float = 0.0
    fa: float = 0.0
    num_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou": round(self.iou * 100, 2),
            "acc": round(self.acc * 100, 2),
            "pd": round(self.pd * 100, 2),
            "fa": round(self.fa, 6),
            "num_samples": self.num_samples,
        }


def compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """Intersection over Union for binary masks."""
    pred_bin = (pred > 0.5).astype(bool)
    target_bin = (target > 0.5).astype(bool)
    intersection = np.logical_and(pred_bin, target_bin).sum()
    union = np.logical_or(pred_bin, target_bin).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)


def compute_acc(pred: np.ndarray, target: np.ndarray) -> float:
    """Pixel-level accuracy for binary segmentation."""
    pred_bin = (pred > 0.5).astype(bool)
    target_bin = (target > 0.5).astype(bool)
    total = pred_bin.size
    if total == 0:
        return 0.0
    correct = np.equal(pred_bin, target_bin).sum()
    return float(correct / total)


def compute_pd(pred: np.ndarray, target: np.ndarray) -> float:
    """Probability of detection (recall / true positive rate).

    Pd = TP / (TP + FN) — fraction of actual target events detected.
    """
    pred_bin = (pred > 0.5).astype(bool)
    target_bin = (target > 0.5).astype(bool)
    tp = np.logical_and(pred_bin, target_bin).sum()
    fn = np.logical_and(~pred_bin, target_bin).sum()
    denom = tp + fn
    if denom == 0:
        return 0.0
    return float(tp / denom)


def compute_fa(pred: np.ndarray, target: np.ndarray) -> float:
    """False alarm rate.

    Fa = FP / (FP + TN) — fraction of non-target events falsely detected.
    Paper target: <= 2.5e-4.
    """
    pred_bin = (pred > 0.5).astype(bool)
    target_bin = (target > 0.5).astype(bool)
    fp = np.logical_and(pred_bin, ~target_bin).sum()
    tn = np.logical_and(~pred_bin, ~target_bin).sum()
    denom = fp + tn
    if denom == 0:
        return 0.0
    return float(fp / denom)


def evaluate_sample(pred: np.ndarray, target: np.ndarray) -> SegmentationMetrics:
    """Evaluate a single prediction against ground truth."""
    return SegmentationMetrics(
        iou=compute_iou(pred, target),
        acc=compute_acc(pred, target),
        pd=compute_pd(pred, target),
        fa=compute_fa(pred, target),
        num_samples=1,
    )


@dataclass
class AggregateMetrics:
    """Accumulates metrics across samples for final reporting."""

    _ious: list[float] = field(default_factory=list)
    _accs: list[float] = field(default_factory=list)
    _pds: list[float] = field(default_factory=list)
    _fas: list[float] = field(default_factory=list)

    def add(self, m: SegmentationMetrics) -> None:
        self._ious.append(m.iou)
        self._accs.append(m.acc)
        self._pds.append(m.pd)
        self._fas.append(m.fa)

    def summarize(self) -> SegmentationMetrics:
        n = len(self._ious)
        if n == 0:
            return SegmentationMetrics()
        return SegmentationMetrics(
            iou=float(np.mean(self._ious)),
            acc=float(np.mean(self._accs)),
            pd=float(np.mean(self._pds)),
            fa=float(np.mean(self._fas)),
            num_samples=n,
        )


@dataclass
class RuntimeProfile:
    """Captures inference runtime statistics."""

    times_ms: list[float] = field(default_factory=list)

    def add(self, elapsed_ms: float) -> None:
        self.times_ms.append(elapsed_ms)

    def summarize(self) -> dict[str, Any]:
        if not self.times_ms:
            return {"mean_ms": 0.0, "std_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "n": 0}
        arr = np.array(self.times_ms)
        return {
            "mean_ms": round(float(arr.mean()), 2),
            "std_ms": round(float(arr.std()), 2),
            "min_ms": round(float(arr.min()), 2),
            "max_ms": round(float(arr.max()), 2),
            "n": len(self.times_ms),
        }


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def build_evaluation_report(
    metrics: SegmentationMetrics,
    runtime: RuntimeProfile,
    paper_targets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build a structured evaluation report comparing results to paper targets."""
    if paper_targets is None:
        paper_targets = {
            "iou": 55.18,
            "acc": 65.02,
            "pd": 77.53,
            "fa": 1.63e-4,
            "runtime_ms": 35.9,
        }

    m = metrics.to_dict()
    rt = runtime.summarize()

    comparisons = {}
    for key in ["iou", "acc", "pd"]:
        ours = m.get(key, 0.0)
        theirs = paper_targets.get(key, 0.0)
        delta = ours - theirs
        comparisons[key] = {
            "ours": ours,
            "paper": theirs,
            "delta": round(delta, 2),
            "pass": delta >= -5.0,
        }

    fa_ours = m.get("fa", 0.0)
    fa_paper = paper_targets.get("fa", 0.0)
    comparisons["fa"] = {
        "ours": fa_ours,
        "paper": fa_paper,
        "delta": round(fa_ours - fa_paper, 6),
        "pass": fa_ours <= fa_paper * 1.5,
    }

    return {
        "metrics": m,
        "runtime": rt,
        "paper_comparison": comparisons,
        "num_samples": metrics.num_samples,
    }
