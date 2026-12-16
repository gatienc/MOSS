"""Loss functions for semantic segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SegmentationKLLoss(nn.Module):
    """KL divergence from the label histogram of each output cell to its softmax.

    Used to train THREASURE-Net and SERA-H on target grids coarser than the label grid. The one-hot
    labels are area-pooled onto the (coarser) logit grid, so a cell holds the class distribution of
    the labels it covers. A void class that is also an output class (PASTIS 19) is dropped from the
    softmax and the histogram, which renormalize over the other classes; an out-of-range
    ``ignore_index`` (-100) only drops the pixels. The mean runs over the cells that cover a valid
    label. On the label grid it equals cross-entropy, which is cleaner there. One foreground logit
    ``z`` (a binary task) is the two-class softmax of ``(0, z)``: the KL is then the cell's binary
    cross-entropy against its foreground fraction, minus that fraction's entropy.

    Args:
        ignore_index: Target value excluded from the loss.
    """

    def __init__(self, ignore_index: int = -100) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Loss of (B, C, h, w) ``logits`` and (B, H, W) integer ``target`` labels."""
        if logits.shape[1] == 1:
            logits = torch.cat([torch.zeros_like(logits), logits], dim=1)
        num_classes = logits.shape[1]
        valid = target != self.ignore_index
        onehot = F.one_hot(target.masked_fill(~valid, 0), num_classes).permute(0, 3, 1, 2).float()
        histogram = F.interpolate(onehot * valid[:, None], size=logits.shape[-2:], mode="area")
        kept = [c for c in range(num_classes) if c != self.ignore_index]
        histogram = histogram[:, kept]
        mass = histogram.sum(dim=1)
        loss = F.kl_div(
            F.log_softmax(logits[:, kept], dim=1),
            histogram / mass[:, None].clamp_min(1e-8),
            reduction="none",
        ).sum(dim=1)
        return loss[mass > 0].mean()


class BinaryCrossEntropyLoss(nn.Module):
    """Binary cross-entropy on one foreground logit per pixel, averaged over the valid pixels.

    Args:
        ignore_index: Target value excluded from the loss.
    """

    def __init__(self, ignore_index: int = -100) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Loss of (B, H, W) foreground ``logits`` and (B, H, W) binary ``target``."""
        valid = target != self.ignore_index
        return F.binary_cross_entropy_with_logits(logits[valid], target[valid].float())
