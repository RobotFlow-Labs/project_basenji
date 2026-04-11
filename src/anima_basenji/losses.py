"""STC loss from EV-UAV paper (Section 4.2).

Spatio-Temporal Consistency loss encourages the model to produce
temporally smooth segmentation across event voxel time bins.

Paper hyperparameters: k=3, tau=5, gamma=2
"""

from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = None  # type: ignore[assignment]


def _check_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required for STC loss computation")


class STCLoss:
    """Spatio-Temporal Consistency loss (paper Section 4.2).

    Combines binary cross-entropy with a temporal consistency regularizer
    that penalizes abrupt changes in segmentation across consecutive time bins.

    Args:
        k: Temporal neighborhood size for consistency check.
        tau: Temperature scaling for temporal weighting.
        gamma: Focal loss exponent for hard example mining.
        bce_weight: Weight for BCE component.
        stc_weight: Weight for temporal consistency component.
    """

    def __init__(
        self,
        k: int = 3,
        tau: int = 5,
        gamma: int = 2,
        bce_weight: float = 1.0,
        stc_weight: float = 0.5,
    ) -> None:
        _check_torch()
        self.k = k
        self.tau = tau
        self.gamma = gamma
        self.bce_weight = bce_weight
        self.stc_weight = stc_weight

    def __call__(
        self,
        logits: "torch.Tensor",
        targets: "torch.Tensor",
    ) -> dict[str, "torch.Tensor"]:
        """Compute STC loss.

        Args:
            logits: Model output, shape (B, 1, T, H, W).
            targets: Ground truth, shape (B, 1, T, H, W).

        Returns:
            Dict with 'total', 'bce', 'stc' loss components.
        """
        probs = torch.sigmoid(logits)

        # Focal BCE component
        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        bce_loss = (focal_weight * bce_raw).mean()

        # Temporal consistency component
        T = logits.shape[2]
        stc_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

        if T > 1:
            count = 0
            for dt in range(1, min(self.k + 1, T)):
                diff = (probs[:, :, dt:] - probs[:, :, :-dt]).abs()
                weight = torch.exp(torch.tensor(
                    -dt / self.tau, dtype=logits.dtype, device=logits.device
                ))
                stc_loss = stc_loss + weight * diff.mean()
                count += 1
            if count > 0:
                stc_loss = stc_loss / count

        total = self.bce_weight * bce_loss + self.stc_weight * stc_loss

        return {
            "total": total,
            "bce": bce_loss,
            "stc": stc_loss,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "tau": self.tau,
            "gamma": self.gamma,
            "bce_weight": self.bce_weight,
            "stc_weight": self.stc_weight,
        }
