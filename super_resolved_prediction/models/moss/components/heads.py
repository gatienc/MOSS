"""Direct SR head that maps U-TAE decoder features onto the target grid."""

from typing import Literal

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from super_resolved_prediction.models.moss.components.norm import build_norm_layer


class ProgressiveUpsampleHead(nn.Module):
    """Upsample decoder features onto the target grid, then refine and classify them.

    ``forward_features`` bilinearly interpolates decoder features straight onto the target grid.
    ``classify`` applies the ``last_refine`` conv blocks (3×3 conv + optional norm + ReLU) and the
    3×3 classifier. Flow matching conditions on ``forward_features``, and evaluates ``classify``
    only during joint training (``JointLiteTraining``). With ``share_last_refine``,
    ``forward_features`` also applies ``last_refine``, so the flow conditions on its output and
    ``classify`` is the classifier alone.

    Args:
        feature_dim: Decoder channels.
        num_classes: Classifier output channels.
        last_refine_hidden_dim: One width per target-grid conv before the classifier; may be
            empty.
        norm: Refinement normalization, or None to omit it.
        share_last_refine: Move the ``last_refine`` convs from ``classify`` into
            ``forward_features``.
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        *,
        last_refine_hidden_dim: list[int],
        norm: Literal["group", "batch", "instance"] | None = "batch",
        share_last_refine: bool = False,
    ) -> None:
        super().__init__()
        refined_channels = (last_refine_hidden_dim or [feature_dim])[-1]
        self.share_last_refine = share_last_refine
        self.feature_out_channels = refined_channels if share_last_refine else feature_dim
        self.norm = norm
        self.last_refine = self._conv_stack(feature_dim, last_refine_hidden_dim)
        self.classifier = nn.Conv2d(
            refined_channels,
            num_classes,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
        )

    def _conv_stack(self, in_channels: int, widths: list[int]) -> nn.Sequential:
        """Build a refinement chain through the requested widths."""
        layers: list[nn.Module] = []
        for width in widths:
            layers.append(
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1, padding_mode="reflect")
            )
            norm = build_norm_layer(self.norm, width)
            if norm is not None:
                layers.append(norm)
            layers.append(nn.ReLU())
            in_channels = width
        return nn.Sequential(*layers)

    def forward_features(self, features: Tensor, target_size: tuple[int, int]) -> Tensor:
        """Bilinearly interpolate decoder features onto the target grid."""
        x = F.interpolate(features, size=target_size, mode="bilinear")
        return self.last_refine(x) if self.share_last_refine else x

    def classify(self, features: Tensor) -> Tensor:
        """Apply the 3×3 classifier, after ``last_refine`` unless it is shared."""
        return self.classifier(features if self.share_last_refine else self.last_refine(features))

    def forward(self, features: Tensor, target_size: tuple[int, int]) -> Tensor:
        return self.classify(self.forward_features(features, target_size))
