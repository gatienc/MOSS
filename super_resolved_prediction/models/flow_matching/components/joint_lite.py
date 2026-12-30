"""Joint MOSS-Lite training inside MOSS-Flow, with a cosine transition between the two losses."""

import math
from typing import cast

import torch
from torch import Tensor, nn
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex

from super_resolved_prediction.models.moss.components.segmentation_lifecycle import (
    f1_score_metrics,
)
from super_resolved_prediction.models.moss.moss_lite import supervised_segmentation_step


class JointLiteTraining(nn.Module):
    """Train the MOSS-Lite head (``feature_head.classify``) jointly with MOSS-Flow.

    Both heads read the same target-grid features. The training loss is
    ``w_lite * L_lite + (1 - w_lite) * L_flow``: ``w_lite`` follows a half cosine from ``start``
    at epoch 0 to ``end`` at ``transition_epochs``, then stays at ``end``. The epoch is
    fractional, so the weights change at each step.

    When ``binary_target=True``, multiclass targets (e.g. ``{0: bg, 1: outer, 2: inner}``) are
    collapsed to binary foreground ``(target > 0)`` for the MOSS-Lite loss and metrics while the
    generative flow still models all classes.

    Args:
        criterion: MOSS-Lite loss (see ``supervised_segmentation_step``); its ``ignore_index``
            is also the void label of the MOSS-Lite metrics.
        transition_epochs: Epochs of the cosine transition.
        start: MOSS-Lite loss weight at epoch 0.
        end: MOSS-Lite loss weight from ``transition_epochs`` on.
        binary_target: Collapse non-void multiclass targets to binary ``(target > 0)`` for
            MOSS-Lite supervision and metrics.
    """

    def __init__(
        self,
        criterion: nn.Module,
        transition_epochs: float = 100.0,
        start: float = 0.9,
        end: float = 0.1,
        binary_target: bool = False,
    ) -> None:
        super().__init__()
        assert transition_epochs > 0 and 0.0 <= start <= 1.0 and 0.0 <= end <= 1.0
        self.criterion = criterion
        self.ignore_index = cast(int, criterion.ignore_index)
        self.transition_epochs = transition_epochs
        self.start = start
        self.end = end
        self.binary_target = binary_target
        self.val_metrics = MetricCollection({})
        self.test_metrics = MetricCollection({})

    def prepare_target(self, target: Tensor) -> Tensor:
        """Map targets to binary foreground when ``binary_target=True``, preserving ``ignore_index``."""
        if not self.binary_target:
            return target
        return torch.where(target == self.ignore_index, target, (target > 0).long())

    def configure_metrics(self, num_classes: int, f1_metric: bool) -> None:
        """Build the MOSS-Lite metrics: accuracy, mIoU, and optionally F1/precision/recall."""
        eff_classes = 2 if self.binary_target else num_classes
        metrics = MetricCollection(
            {
                # Overall pixel accuracy, as MOSS-Lite.
                "acc": MulticlassAccuracy(
                    eff_classes, average="micro", ignore_index=self.ignore_index
                ),
                "miou": MulticlassJaccardIndex(eff_classes, ignore_index=self.ignore_index),
                **(f1_score_metrics(eff_classes, self.ignore_index) if f1_metric else {}),
            }
        )
        self.val_metrics = metrics.clone(prefix="val/lite/")
        self.test_metrics = metrics.clone(prefix="test/lite/")

    def is_active(self, epoch: float) -> bool:
        """Whether the loss weights still change during ``epoch``."""
        return epoch < self.transition_epochs

    def lite_weight(self, epoch: float) -> float:
        """MOSS-Lite loss weight at a fractional epoch; the flow weight is its complement."""
        progress = min(epoch / self.transition_epochs, 1.0)
        return self.end + (self.start - self.end) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def step(self, logits: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        """MOSS-Lite loss and label-grid predictions of the head logits and long labels."""
        return supervised_segmentation_step(
            logits, self.prepare_target(target), self.criterion, self.ignore_index
        )
