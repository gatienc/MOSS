"""Shared normalization-layer builder.

Mirrors the original U-TAE ``ConvLayer`` (utae-paps) norm selection exactly: ``batch`` →
BatchNorm2d, ``instance`` → InstanceNorm2d, ``group`` → GroupNorm with ``n_groups`` groups (4 in
the original), anything else → no norm layer.

The original convention is GroupNorm(4) inside the encoder (``encoder_norm="group"``) and BatchNorm
in the decoder — which is why conv stacks outside the encoder default to ``batch``.
"""

import torch.nn as nn


def build_norm_layer(norm: str | None, num_feats: int, n_groups: int = 4) -> nn.Module | None:
    """Build the normalization layer for ``num_feats`` channels, or ``None``.

    Args:
        norm: ``batch``, ``instance``, ``group``, or anything else (incl. ``None``)
            for no normalization.
        num_feats: Number of channels the layer normalizes.
        n_groups: Group count when ``norm == "group"`` (4, as in the original U-TAE).
    """
    if norm == "batch":
        return nn.BatchNorm2d(num_feats)
    if norm == "instance":
        return nn.InstanceNorm2d(num_feats)
    if norm == "group":
        return nn.GroupNorm(num_channels=num_feats, num_groups=n_groups)
    return None
