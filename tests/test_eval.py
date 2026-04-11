"""Tests for BASENJI evaluation metrics — paper Section 5.2."""

import numpy as np

from anima_basenji.eval import (
    AggregateMetrics,
    RuntimeProfile,
    Timer,
    build_evaluation_report,
    compute_acc,
    compute_fa,
    compute_iou,
    compute_pd,
    evaluate_sample,
)


def test_iou_perfect():
    mask = np.ones((10, 10), dtype=np.float32)
    assert compute_iou(mask, mask) == 1.0


def test_iou_no_overlap():
    pred = np.ones((10, 10), dtype=np.float32)
    target = np.zeros((10, 10), dtype=np.float32)
    assert compute_iou(pred, target) == 0.0


def test_iou_partial():
    pred = np.zeros((10, 10), dtype=np.float32)
    target = np.zeros((10, 10), dtype=np.float32)
    pred[:5, :] = 1.0
    target[:3, :] = 1.0
    iou = compute_iou(pred, target)
    assert 0.0 < iou < 1.0
    assert abs(iou - 3.0 / 5.0) < 1e-6


def test_iou_empty():
    empty = np.zeros((10, 10), dtype=np.float32)
    assert compute_iou(empty, empty) == 1.0


def test_acc_perfect():
    mask = np.ones((10, 10), dtype=np.float32)
    assert compute_acc(mask, mask) == 1.0


def test_acc_half():
    pred = np.zeros((10, 10), dtype=np.float32)
    target = np.zeros((10, 10), dtype=np.float32)
    pred[:5, :] = 1.0
    acc = compute_acc(pred, target)
    assert abs(acc - 0.5) < 1e-6


def test_pd_perfect():
    mask = np.ones((10, 10), dtype=np.float32)
    assert compute_pd(mask, mask) == 1.0


def test_pd_zero():
    pred = np.zeros((10, 10), dtype=np.float32)
    target = np.ones((10, 10), dtype=np.float32)
    assert compute_pd(pred, target) == 0.0


def test_fa_zero():
    target = np.ones((10, 10), dtype=np.float32)
    assert compute_fa(target, target) == 0.0


def test_fa_all_false():
    pred = np.ones((10, 10), dtype=np.float32)
    target = np.zeros((10, 10), dtype=np.float32)
    assert compute_fa(pred, target) == 1.0


def test_evaluate_sample():
    pred = np.ones((10, 10), dtype=np.float32)
    target = np.ones((10, 10), dtype=np.float32)
    m = evaluate_sample(pred, target)
    assert m.iou == 1.0
    assert m.acc == 1.0
    assert m.pd == 1.0
    assert m.fa == 0.0
    assert m.num_samples == 1


def test_aggregate_metrics():
    agg = AggregateMetrics()
    for _ in range(5):
        m = evaluate_sample(
            np.ones((4, 4), dtype=np.float32),
            np.ones((4, 4), dtype=np.float32),
        )
        agg.add(m)
    summary = agg.summarize()
    assert summary.num_samples == 5
    assert summary.iou == 1.0


def test_runtime_profile():
    rp = RuntimeProfile()
    rp.add(10.0)
    rp.add(20.0)
    rp.add(30.0)
    s = rp.summarize()
    assert s["n"] == 3
    assert abs(s["mean_ms"] - 20.0) < 1e-6


def test_timer():
    with Timer() as t:
        _ = sum(range(1000))
    assert t.elapsed_ms >= 0.0


def test_build_evaluation_report():
    m = evaluate_sample(
        np.ones((10, 10), dtype=np.float32),
        np.ones((10, 10), dtype=np.float32),
    )
    rp = RuntimeProfile()
    rp.add(35.0)
    report = build_evaluation_report(m, rp)
    assert "metrics" in report
    assert "runtime" in report
    assert "paper_comparison" in report
    assert report["paper_comparison"]["iou"]["pass"] is True
