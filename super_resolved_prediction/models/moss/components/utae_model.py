"""Pure UTAE model container: encoder + segmentation head.

No training logic — just ``nn.Module`` forward that maps time series to logits. Input padding for
strided conv compatibility is handled internally. ``temporal_embedding`` (days-since-reference for
sinusoidal temporal encoding in LTAE) is accepted from the caller and passed through to the UTAE
encoder.
"""

from __future__ import annotations

import math
from typing import cast

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from super_resolved_prediction.models.moss.components.utae import UTAE


class UTAEModel(nn.Module):
    """UTAE encoder + configurable segmentation head.

    Handles input padding (for strided conv divisibility) internally.
    ``temporal_embedding`` (B, T) is a float tensor of days-since-reference for the sinusoidal
    temporal encoding in LTAE.

    ``forward`` returns logits tensor of shape ``(B, num_classes, H, W)``.

    Args:
        encoder: UTAE encoder.
        seg_head: Segmentation head (features → logits); ``None`` when only ``get_features`` is
            used (flow matching).
    """

    def __init__(self, encoder: UTAE, seg_head: nn.Module | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.seg_head = seg_head
        # The strided convs run on the output grid (scale p/q), whose size must be an integer
        # divisible by m = 2 ** (n_stages - 1): the input size must be a multiple of q·m/gcd(p, m).
        scale, m = encoder.output_scale, 2 ** (encoder.n_stages - 1)
        self._min_size = scale.denominator * m // math.gcd(scale.numerator, m)

    def forward(
        self,
        s2: Tensor,
        target_size: tuple[int, int],
        temporal_embedding: Tensor,
        target_doy: Tensor | None = None,
    ) -> Tensor:
        """Encode time series and produce HR logits.

        Args:
            s2: (B, T, C, H, W) time series.
            target_size: (H_target, W_target) for the output.
            temporal_embedding: (B, T) days-since-reference for sinusoidal
                temporal encoding.
            target_doy: Optional (B,) target label day-of-year for seasonal FiLM conditioning.

        Returns:
            Logits of shape (B, num_classes, H_target, W_target).
        """
        features = self.get_features(s2, temporal_embedding, target_doy=target_doy)
        head = cast(nn.Module, self.seg_head)
        if target_doy is not None and getattr(head, "doy_film", None) is not None:
            return head(features, target_size, target_doy=target_doy)
        return head(features, target_size)

    def get_features(
        self,
        s2: Tensor,
        temporal_embedding: Tensor,
        target_doy: Tensor | None = None,
    ) -> Tensor:
        """Return (B, utae_decoder_widths[0], H', W') decoder features on the encoder's output
        grid.

        ``(H', W')`` is ``(H, W)`` times ``encoder.output_scale``, rounded. Pads the spatial dims
        (replicate, bottom/right) only when the strided convs would not divide every level of the
        output grid exactly, and crops the features back.

        Args:
            s2: (B, T, C, H, W) time series.
            temporal_embedding: (B, T) days-since-reference.
            target_doy: Optional (B,) target acquisition day-of-year for LTAE conditioning.
        """
        B, T, C, H, W = s2.shape
        h_up = -(-H // self._min_size) * self._min_size
        w_up = -(-W // self._min_size) * self._min_size
        x = s2
        if (h_up, w_up) != (H, W):
            x = F.pad(s2.reshape(B * T, C, H, W), (0, w_up - W, 0, h_up - H), mode="replicate")
            x = x.reshape(B, T, C, h_up, w_up)
        features = self.encoder(
            x, temporal_embedding=temporal_embedding, target_doy=target_doy
        )
        scale = self.encoder.output_scale
        return features[..., : round(H * scale), : round(W * scale)]
