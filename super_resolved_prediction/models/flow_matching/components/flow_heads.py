"""Endpoint heads for categorical and binary discrete flow matching."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SegmentationFlowHead(nn.Module):
    """Categorical flow endpoint with a plain endpoint cross-entropy loss."""

    def __init__(self, num_classes: int = 19, ignore_index: int = 19) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.channels = num_classes
        self.ignore_index = ignore_index
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="none")

    def endpoint(self, target: Tensor, valid: Tensor) -> Tensor:
        """Return a one-hot hard-label or soft-histogram endpoint."""
        if target.dim() == 4:
            endpoint = target.float()
        else:
            safe = target.clamp(0, self.num_classes - 1)
            endpoint = F.one_hot(safe, self.num_classes).permute(0, 3, 1, 2).float()
        return endpoint * valid[:, None]

    def prediction(self, raw_prediction: Tensor) -> Tensor:
        """Map endpoint logits to class probabilities."""
        return raw_prediction.softmax(dim=1, dtype=torch.float32)

    def x_loss_values(self, raw_prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
        """Compute the per-pixel categorical cross-entropy."""
        if target.dim() == 4:
            endpoint = self.endpoint(target, valid)
            values = (-endpoint * raw_prediction.log_softmax(dim=1)).sum(dim=1)
        else:
            values = self.criterion(raw_prediction, target)
        return values.masked_fill(~valid, 0.0)


class BinarySegmentationFlowHead(nn.Module):
    """Binary flow endpoint represented by one foreground probability, with a plain endpoint BCE
    loss."""

    num_classes = 2
    channels = 1

    def __init__(self, ignore_index: int = -100) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def endpoint(self, target: Tensor, valid: Tensor) -> Tensor:
        """Return a scalar binary endpoint, zero on invalid pixels."""
        return target.masked_fill(~valid, 0)[:, None].float()

    def prediction(self, raw_prediction: Tensor) -> Tensor:
        """Map the raw foreground logit to a probability."""
        return raw_prediction.sigmoid().float()

    def x_loss_values(self, raw_prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
        """Compute the per-pixel binary cross-entropy."""
        values = F.binary_cross_entropy_with_logits(
            raw_prediction[:, 0], self.endpoint(target, valid)[:, 0], reduction="none"
        )
        return values.masked_fill(~valid, 0.0)
