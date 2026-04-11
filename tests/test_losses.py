"""Tests for STC loss from paper Section 4.2."""

import pytest
import torch

from anima_basenji.losses import STCLoss


def test_stc_loss_basic():
    loss_fn = STCLoss(k=3, tau=5, gamma=2)
    logits = torch.randn(1, 1, 8, 16, 16)
    targets = torch.zeros(1, 1, 8, 16, 16)
    result = loss_fn(logits, targets)
    assert "total" in result
    assert "bce" in result
    assert "stc" in result
    assert result["total"].item() >= 0


def test_stc_loss_perfect_prediction():
    loss_fn = STCLoss(k=3, tau=5, gamma=2)
    targets = torch.ones(1, 1, 4, 8, 8)
    logits = torch.full_like(targets, 10.0)  # high logit -> sigmoid ~1
    result = loss_fn(logits, targets)
    assert result["bce"].item() < 0.01


def test_stc_loss_temporal_consistency():
    loss_fn = STCLoss(k=3, tau=5, gamma=2)
    # Temporally smooth prediction
    smooth = torch.zeros(1, 1, 8, 8, 8)
    # Temporally noisy prediction
    noisy = torch.randn(1, 1, 8, 8, 8) * 5
    targets = torch.zeros(1, 1, 8, 8, 8)

    smooth_result = loss_fn(smooth, targets)
    noisy_result = loss_fn(noisy, targets)
    # Noisy should have higher STC loss
    assert noisy_result["stc"].item() >= smooth_result["stc"].item()


def test_stc_loss_to_dict():
    loss_fn = STCLoss(k=3, tau=5, gamma=2)
    d = loss_fn.to_dict()
    assert d["k"] == 3
    assert d["tau"] == 5
    assert d["gamma"] == 2


def test_stc_loss_single_time_bin():
    loss_fn = STCLoss(k=3, tau=5, gamma=2)
    logits = torch.randn(1, 1, 1, 8, 8)
    targets = torch.zeros(1, 1, 1, 8, 8)
    result = loss_fn(logits, targets)
    # STC should be zero with single time bin
    assert result["stc"].item() == 0.0
